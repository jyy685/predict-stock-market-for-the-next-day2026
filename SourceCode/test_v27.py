"""Synthetic leakage, rank and volatility tests plus reconciliation of the complete V27 archive."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import evaluate_v27 as evaluation
import inference_v27 as api
import audit_v27 as audit
import ordinal_v27 as model
import targets_v27 as tx


def fixture(stop=5,n=100):
    dates = np.repeat(np.arange(stop+1),n)
    ids = np.tile(np.arange(n),stop+1)
    now = (ids+dates)%n - n*.5 + .5
    next_value = (ids+dates+1)%n - n*.5 + .5
    return pd.DataFrame(dict(date_enc=dates,Stk_enc=ids,sample_id=np.arange(len(ids)),
                             feature013=now,up_lag0=(now>0).astype(int),label=(next_value>0).astype(int)))


class TargetAudit(unittest.TestCase):
    def test_exact_join_and_terminal_label_ignored(self):
        x = fixture()
        y,d,info = tx.calculate(x,5)
        self.assertTrue(info["passed"])
        self.assertEqual(d.source_day.max(),5)
        self.assertEqual(y.date_enc.max(),4)
        self.assertEqual(info["eligible"],500)
        np.testing.assert_allclose(y.ordinal,y.raw_rank)
        self.assertEqual(y.ordinal.min(),.005)
        x.loc[x.date_enc==5,"label"] = -999
        same,_,_ = tx.calculate(x,5)
        pd.testing.assert_frame_equal(y,same)

    def test_missing_day_is_not_spliced_and_zero_not_used(self):
        x = fixture()
        x = x.loc[~((x.date_enc==2)&(x.Stk_enc==42))].copy()
        x.loc[(x.date_enc==4)&(x.Stk_enc==11),"feature013"] = 0.
        y,_,info = tx.calculate(x,5)
        self.assertTrue(info["proxy_eligible"])
        self.assertEqual(info["paired"],498)
        self.assertEqual(info["eligible"],497)
        self.assertNotIn(142,y.sample_id.values)
        self.assertNotIn(311,y.sample_id.values)
        self.assertIn(342,y.sample_id.values)

    def test_missing_and_duplicated_keys(self):
        x = fixture()
        for bad in [x[x.date_enc!=2],pd.concat([x,x.tail(1)]),x.assign(sample_id=0)]:
            with self.assertRaises(ValueError):
                tx.calculate(bad,5)
        with self.assertRaises(ValueError):
            tx.calculate(x,4)
        with self.assertRaises(ValueError):
            tx.prefix(250)

    def test_outlier_separates_two_rank_definitions(self):
        x = fixture()
        x.loc[(x.date_enc==2)&(x.Stk_enc==85),"feature013"]=-200.
        y,_,info = tx.calculate(x,5)
        self.assertFalse(info["passed"])
        self.assertTrue(info["proxy_eligible"])
        pos = y.loc[y.sample_id==185].iloc[0]
        self.assertGreater(pos.ordinal,.5)
        self.assertLess(pos.raw_rank,.01)
        self.assertGreater(info["boundary_disagree"],0)

    def test_tied_amplitudes_have_their_average_rank(self):
        x = fixture()
        x.loc[(x.date_enc==1)&x.Stk_enc.isin([51,52]),"feature013"]=3.
        y,_,_ = tx.calculate(x,5)
        vals = y.loc[y.sample_id.isin([51,52]),"ordinal"]
        self.assertEqual(vals.nunique(),1)
        self.assertAlmostEqual(vals.iloc[0],.53)

    def test_low_coverage_only_permits_fallback(self):
        x = fixture()
        x.loc[x.date_enc==2,"up_lag0"]=-1
        y,_,info = tx.calculate(x,5)
        self.assertFalse(info["proxy_eligible"])
        self.assertNotIn("ordinal",y)


class ModelTests(unittest.TestCase):
    def test_balanced_weights_with_one_class_day(self):
        dates = np.array([0,0,0,1,1,1,1,2,2])
        y = np.array([0,0,1,1,1,1,0,1,1])
        keep,w = model.weights(dates,y)
        np.testing.assert_array_equal(keep,dates<2)
        by = np.bincount((dates*2+y)[keep],weights=w)
        np.testing.assert_allclose(by,w.sum()/4)

    def test_permutation_preserves_each_day_and_class(self):
        y,_,_ = tx.calculate(fixture(),5)
        shifted = model.shuffled(y.ordinal.to_numpy(),y.label.to_numpy(),y.date_enc.to_numpy(),99)
        self.assertGreater((shifted!=y.ordinal).mean(),.9)
        for _,g in y.assign(shuffled=shifted).groupby(["date_enc","label"]):
            np.testing.assert_array_equal(np.sort(g.ordinal),np.sort(g.shuffled))

    def test_lower_boundary_in_strong_market(self):
        rng = np.random.default_rng(12)
        ids = np.repeat([0,1,2],20)
        raw = rng.normal(size=(len(ids),3))
        actual = model.interpolate(raw,np.array([10.,0.,-10.]),ids)
        expected = model.within(raw[np.arange(len(ids)),ids],ids)
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_mixture_preserves_benchmark_moments(self):
        rng = np.random.default_rng(94)
        ids = np.repeat([0,1,2],35)
        raw = rng.normal(size=(len(ids),3))
        x = rng.normal(size=len(ids))*(ids+1)+ids
        out = model.combine(x,ids,{"ordinal":raw})["ordinal20"]
        for k in range(3):
            for f in (np.mean,np.std):
                self.assertAlmostEqual(f(x[ids==k]),f(out[ids==k]),places=11)
        with self.assertRaises(ValueError):
            model.combine(x,ids,{"ordinal":raw},strength=-1.)

    def test_inference_shuffling_and_isolation(self):
        rng = np.random.default_rng(14)
        frame = fixture(43,n=100)
        source = frame.loc[frame.date_enc<=40]
        x = frame[model.KEYS].copy()
        x[model.INPUTS] = rng.normal(size=(len(x),len(model.INPUTS)))
        x["v_size"] = x.Stk_enc/100
        x["v_change_rank"] = (frame.feature013+50.)/100.
        train = x.loc[x.date_enc<=40]
        obs = x.loc[x.date_enc>=42]
        pred = api.fit(train,source,"ordinal20")
        base = rng.normal(size=len(obs))
        scores = api.apply(pred,obs,base)
        order = rng.permutation(len(obs))
        np.testing.assert_allclose(api.apply(pred,obs.iloc[order],base[order]),scores[order])
        np.testing.assert_allclose(api.apply(pred,obs.iloc[:100],base[:100]),scores[:100])
        with self.assertRaises(ValueError):
            api.apply(pred,obs.assign(ordinal=.25),base)
        with self.assertRaises(ValueError):
            api.apply(pred,obs.assign(date_enc=obs.date_enc-1),base)
        with self.assertRaises(ValueError):
            api.fit(train.assign(label=0),source)
        with self.assertRaises(ValueError):
            api.fit(train,source.assign(date_enc=250))
        with self.assertRaises(ValueError):
            model.nodes("unavailable")

    def test_slice_auc_includes_single_class_days_in_cross_pairs(self):
        dates = np.repeat([0,1,2],3)
        y = np.array([0,0,0,1,1,0,1,1,1])
        s = np.array([.1,.4,.8,.6,.7,.5,.4,.4,.7])
        r = evaluation.slice_auc(dates,y,s)
        self.assertEqual(r["usable"],1)
        self.assertEqual(r["dates"],3)
        self.assertAlmostEqual(r["pooled"],roc_auc_score(y,s))
        self.assertAlmostEqual(r["daily"],1.)
        i,j = np.where((y[:,None]==1)&(y[None,:]==0)&(dates[:,None]!=dates[None,:]))
        self.assertAlmostEqual(r["cross"],np.mean((s[i]>s[j])+.5*(s[i]==s[j])))

    def test_spacing(self):
        for k,length in ((16,200),(18,225)):
            draws = evaluation.sample_dates(k,length,reps=20)
            self.assertTrue(np.diff(draws,axis=1).min()>=12)
            self.assertLess(draws.max(),length)

    def test_market_direction_pairs_reconcile_exactly(self):
        rng = np.random.default_rng(317)
        dates = np.repeat(np.arange(8),50)
        y = rng.integers(0,2,size=len(dates))
        base = rng.normal(size=len(dates))
        scores = {k:base+rng.normal(size=len(dates))*.1 for k in audit.NAMES}
        results,_ = audit.pair_effects(scores,dates,y,"simulation")
        report = pd.DataFrame(results).groupby("model")
        for key,d in report:
            expected = roc_auc_score(y,scores[key])-roc_auc_score(y,scores[evaluation.BASE])
            self.assertAlmostEqual(d.share.sum(),1.,places=12)
            self.assertAlmostEqual(d.contribution.sum(),expected,places=12)


class ArchiveTest(unittest.TestCase):
    def test_alignment_and_historical_reports(self):
        info = json.loads(tx.RECORD.read_text(encoding="utf-8"))
        self.assertFalse(info["uses_test"])
        self.assertFalse(info["validation_labels_for_fit"])
        self.assertTrue(info["diagnostics"])
        for name,digest in info["sha256"].items():
            path = (tx.OUT if name.endswith(".md") else Path("SourceCode"))/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
        log = pd.read_csv(tx.OUT/"alignment.csv")
        self.assertTrue(log.proxy_eligible.all())
        self.assertTrue((log.source_end==log.origin-2).all())
        self.assertTrue((log.feature_end==log.origin-3).all())
        self.assertTrue((log.agreed==log.known).all())
        for tag, group in [("main",evaluation.ROLLING),("diagnostic",evaluation.OFFSETS)]:
            scores = pd.read_csv(tx.OUT/f"{tag}_folds.csv",dtype={"period":str})
            summary = pd.read_csv(tx.OUT/f"{tag}_summary.csv").set_index("model")
            stats = scores[scores.period.isin(group)].groupby("model")[evaluation.METRICS].mean()
            np.testing.assert_allclose(stats,summary.loc[stats.index,evaluation.METRICS],rtol=0.,atol=2e-10)
            self.assertEqual(set(summary.index),set(evaluation.FIXED))

    def test_stress_and_api_archive(self):
        checks = pd.read_csv(tx.OUT/"api_check.csv")
        self.assertEqual(set(checks.model),set(api.CHOICES))
        self.assertEqual(len(checks),8)
        self.assertLess(checks.max_abs.max(),1e-11)
        self.assertLess(checks.single_snapshot_error.max(),1e-11)
        placebo = pd.read_csv(tx.OUT/"permutation_summary.csv")
        self.assertTrue((placebo.controls==5).all())
        wide = pd.read_csv(tx.OUT/"wide.csv")
        self.assertEqual(set(wide.days),{16,18})
        self.assertTrue((wide.source_end==48).all())
        full = pd.read_csv(tx.OUT/"full_train.csv")
        self.assertTrue((full.feature_end==248).all())
        self.assertTrue((full.source_end==249).all())
        self.assertTrue((full.features==45).all())
        self.assertTrue((full.min_trees==64).all())


if __name__=="__main__":
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    model.SETTINGS["n_jobs"] = 1
    with threadpool_limits(limits=1):
        unittest.main()
