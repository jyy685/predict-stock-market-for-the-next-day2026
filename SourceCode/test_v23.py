"""Unit tests and archive reconciliation. Execute after transmission_v23.py --diagnostics."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import features_v23 as ft
import transmission_v23 as tx
import audit_v23 as audit


class GraphTest(unittest.TestCase):
    def test_roles_do_not_overlap_or_use_invalid_rows(self):
        sec = np.repeat(np.arange(3), [11,12,14])
        size = np.linspace(.01,.99,len(sec))
        valid = np.ones(len(sec),bool)
        valid[-1] = False
        leaders, followers = ft.split_roles(sec, size, np.zeros(len(sec)), valid)
        np.testing.assert_array_equal(np.bincount(sec[leaders],minlength=3), [0,3,4])
        self.assertFalse((leaders & followers).any())
        self.assertFalse(leaders[-1] or followers[-1])
        self.assertFalse((leaders | followers)[:11].any())

    def test_graph_edges_filtered_and_undirected(self):
        table = pa.table(dict(date_enc=[10]*6, Stk_enc1=[3,4,6,9,4,9], Stk_enc2=[4,6,9,12,4,3],
                              relation=pa.array(["industry"]*2+["analyst"]*4).dictionary_encode(),
                              weight=[1.,1.,3.,1.,1.,0.]))
        labels, graph = ft.relation_matrices(table, [3,4,6,9], 10)
        np.testing.assert_array_equal(labels, [0,0,0,1])
        self.assertEqual(graph.nnz,2)
        self.assertAlmostEqual(graph[3,2], np.log(4))
        self.assertEqual(graph[3,2],graph[2,3])
        with self.assertRaises(ValueError):
            ft.relation_matrices(table, [3,4,6,9], 11)
        with self.assertRaises(ValueError):
            ft.relation_matrices(table, [3,4,6,9], 275)

    def test_operator_sources_never_include_targets(self):
        sector = np.array([0,0,1,1,1])
        leaders = np.array([1,0,1,1,0],dtype=bool)
        analyst = np.ones((5,5))
        analyst[1,2] = analyst[2,1] = 3
        ids, op = ft.operators(sector, csr_matrix(analyst), leaders, ~leaders)
        np.testing.assert_array_equal(ids, [0,2,3])
        np.testing.assert_array_equal(op["industry"][0],[1,4])
        np.testing.assert_allclose(op["industry"][1].toarray(),[[1,0,0],[0,.5,.5]])
        np.testing.assert_allclose(op["bridge"][1].toarray(),[[0,.75,.25],[1,0,0]])
        with self.assertRaises(ValueError):
            ft.operators(sector, csr_matrix(analyst), leaders, leaders)

    def test_permutations_preserve_matching_strata(self):
        rng = np.random.default_rng(95)
        sec = np.repeat(np.arange(8),30)
        size, degree, volume = (rng.uniform(size=len(sec)) for _ in range(3))
        for channel in ft.CHANNELS:
            p = ft.permutations(channel,sec,size,degree,volume,rng)
            self.assertEqual(p.shape,(len(sec),ft.PERMUTATIONS+1))
            np.testing.assert_array_equal(p[:,0],np.arange(len(sec)))
            for j in range(1,p.shape[1]):
                np.testing.assert_array_equal(np.sort(p[:,j]),p[:,0])
                for b in ([size,ft.rank(degree),ft.rank(volume)] if channel=="industry" else [size]):
                    np.testing.assert_array_equal(np.floor(3*b[p[:,j]]),np.floor(3*b))
                if channel == "bridge":
                    np.testing.assert_array_equal(sec[p[:,j]],sec)
            self.assertGreater(np.mean(p[:,1:]!=p[:,[0]]),.5)

    def test_signed_catchup_retreat_and_flat(self):
        g = np.array([[.5,-.5,0.]])
        b = np.array([[.25,-1.,.3]])
        a = np.array([[-1.,.1,0.]])
        pressure = np.array([[1.,-.5,.6]])
        actual = ft.measures(g,b,a,pressure)
        np.testing.assert_allclose(actual, [[.25,.5,.5],[-.5,-.1,-.25],[0.,0.,0.]])
        np.testing.assert_allclose(ft.measures(-g,-b,-a,-pressure),-actual)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = pd.read_parquet(ft.CACHE / "Train_transmission.parquet")
        cls.rate = pd.Series(np.linspace(.2,.8,99))
        cls.fit = tx.fit(cls.table.loc[:98],cls.rate)

    def test_time_boundaries_and_no_observed_targets(self):
        obs = self.table.loc[100:110]
        tx.predict(self.fit,obs)
        for name in ["label","rate","positives","V21"]:
            with self.assertRaises(ValueError):
                tx.predict(self.fit,obs.assign(**{name:0.}))
        with self.assertRaises(ValueError):
            tx.predict(self.fit,self.table.loc[99:110])
        with self.assertRaises(AssertionError):
            tx.fit(self.table.loc[:98],self.rate.rename(index={98:99}))
        with self.assertRaises(ValueError):
            tx.fit(self.table.rename(index={249:250}),pd.Series(np.zeros(250)))

    def test_batch_does_not_change_predictions(self):
        obs = self.table.loc[100:110]
        joint = tx.predict(self.fit, obs)
        individual = pd.concat([tx.predict(self.fit, obs.loc[[k]]) for k in obs.index])
        np.testing.assert_allclose(joint,individual,atol=1e-12,rtol=0.)
        np.testing.assert_array_equal(joint["joint"], -joint.reverse)
        self.assertTrue((joint["joint"].abs()<=tx.CAP).all())
        self.assertTrue(joint.independent_graph.between(0,1).all())

    def test_true_signal_and_negative_controls_are_separate(self):
        t = self.table.loc[100:110]
        _, z = tx.features(t)
        real = t[ft.signal_columns("real")].to_numpy()
        controls = np.stack([t[ft.signal_columns(tag)].to_numpy() for tag in tx.NULL],axis=0)
        np.testing.assert_allclose(z["joint"],real-controls.mean(0))
        np.testing.assert_allclose(z[tx.NULL[0]],controls[0]-controls[1:].mean(0))
        # A change to the real labeling must leave all placebos untouched.
        altered = t.copy()
        altered[ft.signal_columns("real")] = 0.
        _, new = tx.features(altered)
        for tag in tx.NULL:
            np.testing.assert_array_equal(z[tag], new[tag])

    def test_shift_preserves_ranking_and_daily_sd(self):
        rng = np.random.default_rng(27)
        p = tx.predict(self.fit,self.table.loc[100:102])
        dates = np.repeat(p.index.to_numpy(),30)
        base = rng.normal(size=len(dates))
        h = dict(tx.candidates(p,dates,base))["joint"]
        for d in p.index:
            old, new = base[dates==d], h[dates==d]
            self.assertAlmostEqual(new.mean()-old.mean(),p.loc[d,"joint"])
            self.assertAlmostEqual(old.std(),new.std())
            np.testing.assert_array_equal(old.argsort(),new.argsort())

    def test_wide_spacing_and_tie_handling(self):
        draw = tx.sample_dates(19,200,16,reps=11)
        self.assertTrue(np.diff(draw,axis=1).min()>=12)
        self.assertTrue(draw.max()<200)
        rng = np.random.default_rng(43)
        dates = np.repeat(np.arange(200),4)
        y = np.tile([0,1,0,1],200)
        score = rng.integers(0,7,size=800)
        wins = tx.ev.compare_matrix(y,score,np.arange(0,801,4))
        totals = np.full((200,200),4)
        result = tx.subset_sum(wins,draw)/tx.subset_sum(totals,draw)
        for i, obs in enumerate(draw):
            mask = np.isin(dates,obs)
            self.assertAlmostEqual(result[i],roc_auc_score(y[mask],score[mask]),places=12)

    def test_fixed_daily_order_can_change_stock_auc(self):
        y = np.array([1,1,0,1,0,0])
        scores = np.array([.10,.05,-.15,.30,.25,.08])
        dates = np.repeat([0,1],3)
        update = np.array([.1,0.])
        groups, _ = audit.pair_summary(y,dates,scores,update,"synthetic")
        kept = next(item for item in groups if item["category"]=="kept")
        self.assertEqual(kept["pairs"],1)
        self.assertEqual(kept["day_only"],0.)
        self.assertAlmostEqual(kept["total"],1/9)
        self.assertAlmostEqual(kept["total"],roc_auc_score(y,scores+update[dates])-roc_auc_score(y,scores))

    def test_date_only_contribution_sign_and_magnitude(self):
        y = np.array([1,1,0,1,0,0])
        scores = np.array([.1,.1,.1,.3,.3,.3])
        dates = np.repeat([0,1],3)
        groups, _ = audit.pair_summary(y,dates,scores,np.array([.4,0.]),"synthetic")
        fixed = next(item for item in groups if item["category"]=="corrected")
        self.assertEqual(fixed["pairs"],1)
        self.assertAlmostEqual(fixed["total"],1./3.)
        self.assertAlmostEqual(fixed["day_only"],1./3.)


class ArchiveTest(unittest.TestCase):
    def test_archived_dates_metrics_and_hashes(self):
        record = json.loads(tx.RECORD.read_text(encoding="utf-8"))
        self.assertTrue(record["validation"])
        for path in (Path(ft.__file__),Path(tx.__file__),tx.OUT/"protocol.md"):
            self.assertEqual(record["sha256"][path.name],hashlib.sha256(path.read_bytes()).hexdigest())
        for tag, schedule, group in [("main",tx.PRIMARY,tx.ROLLING),("diagnostic",tx.DIAGNOSTICS,tx.OFFSETS)]:
            fold = pd.read_csv(tx.OUT/f"{tag}_folds.csv", dtype={"period":str})
            summary = pd.read_csv(tx.OUT/f"{tag}_summary.csv").set_index("model")
            attrib = pd.read_csv(tx.OUT/f"{tag}_attribution.csv",dtype={"period":str})
            self.assertEqual(set(fold.period),set(schedule))
            for period, dates in schedule.items():
                p = fold[fold.period==period].set_index("model")
                self.assertTrue((p.fit_end==dates[0]-2).all())
                self.assertTrue((p.drop(tx.INDEPENDENT+["V21_market"]).delta_daily==0).all())
                self.assertAlmostEqual(attrib.loc[attrib.period==period,"contribution"].sum(),
                                       p.loc["joint","delta_pooled"],places=8)
                self.assertEqual(sum(k in p.index for k in tx.NULL),ft.PERMUTATIONS)
            mean = fold[fold.period.isin(group)].groupby("model")[tx.METRICS].mean()
            np.testing.assert_allclose(summary.loc[mean.index,tx.METRICS],mean,atol=1e-9,rtol=0.)
        wide = pd.read_csv(tx.OUT/"wide.csv")
        self.assertEqual(set(wide.days),{16,18})
        self.assertTrue((wide.fit_end==48).all())
        audit_table = pd.read_csv(tx.OUT/"pair_groups.csv",dtype={"period":str})
        for tag, p in audit_table.groupby("period"):
            grouped = p.set_index("category")
            for item in ("pairs","moved","total","day_only"):
                self.assertAlmostEqual(grouped.loc[["kept","switched"],item].sum(),
                                       grouped.loc["all",item],places=8,msg=tag)
                self.assertAlmostEqual(grouped.filter(like="kept_",axis=0)[item].sum(),
                                       grouped.loc["kept",item],places=8,msg=tag)
        simulations = pd.read_csv(tx.OUT/"pair_sampling.csv")
        np.testing.assert_allclose(simulations.kept+simulations.switched,simulations.delta,atol=2e-10,rtol=0)


if __name__ == "__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        unittest.main()
