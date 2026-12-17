"""复算程序的单元校验和归档审计。全程仅允许 Train。"""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from train_v28 import hashes, PROTOCOL
from events_v28 import load, snapshot, OUT, CACHE, MANIFEST, TRAIN, ROLL, OFFSETS
from model_v28 import fit_predict, prior, VISIBLE, METHODS
from eval_v28 import archived, METRICS
from stock_v28 import historical, stock_summary, proximity, stock_variant


def table(key):
    return pd.read_csv(OUT/(key+".csv"),float_precision="round_trip",dtype={"period":str})


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0)


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.days = table("Train_events").set_index("date_enc")
        cls.folds = table("folds")
        cls.scores = table("shifts")
        cls.summary = table("summary").set_index("model")
        with np.load(CACHE/"Train_events.npz") as f:
            cls.panel = dict(f)

    def test_hashes(self):
        self.assertEqual(self.manifest["frozen_hash"]["Results/V28/protocol.md"],PROTOCOL)
        for key in ("inputs","frozen_hash"):
            expected = self.manifest[key]
            self.assertEqual(hashes([Path(name) for name in expected]),expected)
        self.assertTrue(self.manifest["train_only"])
        self.assertFalse(self.manifest["uses_test"] or self.manifest["uses_validation"])
        self.assertEqual(self.manifest["last_fit_day"],198)

    def test_leakage_guards(self):
        history = self.days.loc[:98,VISIBLE]
        obs = self.days.loc[100:149,VISIBLE]
        for x,z in ((self.days.loc[:99,VISIBLE],obs),(history,obs.assign(rate=.5)),
                    (history.assign(label=1),obs),(history,obs.assign(date_enc=0)),
                    (history,obs.assign(Stk_enc=0)),(history,obs.rename(index={149:151}))):
            with self.assertRaises(ValueError):
                fit_predict(x,z,"100")
        for call in (lambda:load("unsupported"),lambda:archived("unsupported"),
                     lambda:historical("unsupported",self.panel),
                     lambda:snapshot(pd.DataFrame(dict(label=[1])))):
            with self.assertRaises(ValueError):
                call()
        baseline = fit_predict(history,obs,"100")
        altered = obs.copy()
        altered.iloc[1:] = obs.iloc[:0:-1].to_numpy()
        changed = fit_predict(history,altered,"100")
        for tag in METHODS:
            equal(baseline[1][tag][0],changed[1][tag][0])

    def test_exact_event_identities(self):
        x = self.days
        self.assertEqual(len(x),250)
        self.assertEqual(int(x.n.sum()),794935)
        self.assertTrue((x.valid+x.conflicts==x.known).all())
        self.assertTrue((x.valid>=x.resolved).all())
        self.assertLessEqual(x.max_error.max(),2.e-5)
        self.assertEqual(int((self.panel["case"]>0).sum()),int((x.p10_u_n+x.p10_d_n-2*x.both).sum()))
        self.assertFalse(np.any(self.panel["control"]&(self.panel["case"]>0)))
        daily = np.bincount(self.panel["date"],weights=(self.panel["case"]>0))
        np.testing.assert_array_equal(daily,x.p10_u_n+x.p10_d_n-2*x.both)
        coverage = table("coverage")
        self.assertEqual(len(coverage),8)
        self.assertTrue((coverage.n==coverage.grid+coverage.fallback).all())
        self.assertTrue((coverage.kept==coverage.grid_kept+coverage.fallback_kept).all())
        self.assertTrue((coverage.kept<=coverage.n).all())
        for side in ("u","d"):
            self.assertTrue((x[f"p10_{side}_continuous"]<=x[f"p10_{side}_n"]+1.e-9).all())

    def test_historical_prior(self):
        # Day one has N=5, K=3. Day two has N=15, K=12. Day three has zero exposure.
        theta,p,mass = prior(np.array([5.,15.,0.]),np.array([3.,12.,0.]),np.array([1,2,1]))
        expected = (.3+.6)/(.5+.75)
        equal(theta,expected)
        equal(p[1],(.3+5*expected)/5.5)
        equal(p[2],(.6+5*expected)/5.75)
        equal(p[0],expected)
        equal(mass.sum(),1.25)
        fits = table("priors")
        for key,(origin,a,b) in TRAIN.items():
            block = fits[fits.period==key]
            self.assertTrue((block.fit_end==origin-2).all())
            self.assertTrue((block.groupby(["model","side"]).days.sum()==origin-1).all())
            self.assertTrue(block.expected.between(0.,1.).all())
            scores = self.scores[self.scores.period==key]
            np.testing.assert_array_equal(scores.date_enc,np.arange(a,b+1))
            q = np.quantile(self.days.loc[:origin-2,"breadth"],[.25,.5,.75])
            expected_group = np.searchsorted(q,scores.breadth,side="right")*2
            expected_group += (scores.median_range>=self.days.loc[:origin-2,"median_range"].median())
            np.testing.assert_array_equal(scores.cell,expected_group)
            parts = []
            for side in ("u","d"):
                rates = block[(block.model=="retention")&(block.side==side)].set_index("cell")
                p = rates.loc[scores.cell,"expected"].to_numpy()
                equal(scores[side+"_prior"],p)
                n = scores[side+"_n"].to_numpy()
                parts.append((scores[side+"_k"].to_numpy()-n*p)/(n+5.))
            equal(scores.score_retention,parts[0]-parts[1])
            equal(scores.change_retention,.08*np.tanh(4.*(parts[0]-parts[1])))
            self.assertLessEqual(scores.filter(regex="^change_").abs().to_numpy().max(),.08000001)

    def test_independent_auc(self):
        f = self.folds
        self.assertEqual(len(f),len(TRAIN)*15)
        self.assertFalse(f.duplicated(["period","model"]).any())
        self.assertEqual(set(f.period),set(TRAIN))
        self.assertTrue((f.loc[f.family=="shift","delta_daily"]==0).all())
        self.assertTrue((f.loc[f.family=="independent","daily"]==.5).all())
        for key,(origin,a,b) in TRAIN.items():
            g = f[f.period==key].set_index("model")
            self.assertTrue((g.train_end==origin-2).all())
            for field in METRICS:
                equal(g[field]-g.loc["V21",field],g["delta_"+field])
            rows = self.scores[self.scores.period==key]
            data = historical(key,self.panel)
            ix = data["date"]-a
            y = data["label"]
            pred = data["base"]+rows.change_retention.to_numpy()[ix]
            equal(roc_auc_score(y,pred),g.loc["V21+retention","pooled"])
            auc = [roc_auc_score(y[ix%12==j],pred[ix%12==j]) for j in range(12)]
            equal(np.mean(auc),g.loc["V21+retention","sparse12"])
            equal(roc_auc_score(y,rows.score_retention.to_numpy()[ix]),g.loc["retention","pooled"])

    def test_block_placebo_and_partitions(self):
        f = self.folds[self.folds.model=="V21+retention"].set_index("period")
        parts = table("partitions")
        for key in TRAIN:
            g = parts[parts.period==key].set_index("partition")
            equal(g.loc["long","delta"],f.loc[key,"delta_long12"])
            for pair in (["near","long"],["matched","other"]):
                equal(g.loc[pair,"contribution"].sum(),f.loc[key,"delta_pooled"])
        draws = table("placebo_draws")
        report = table("placebo")
        for metric in ("pooled","sparse12"):
            matrix = draws[draws.metric==metric].pivot(index="period",columns="draw",values="delta")
            equal(matrix.loc[list(ROLL)].mean(),matrix.loc["rolling"])
            for period in (*ROLL,"rolling"):
                row = report[(report.metric==metric)&(report.period==period)].iloc[0]
                group = matrix.loc[period].to_numpy()
                self.assertEqual(len(group),101)
                self.assertEqual(row.wins,int((group[0]>group[1:]).sum()))
                equal(row.observed,group[0])
                target = self.summary.loc["V21+retention"] if period=="rolling" else f.loc[period]
                equal(group[0],target["delta_"+metric])

    def test_stock_matching(self):
        rank = np.array([.5,.4,.49,.39])
        move = np.array([.10,.09,.14,.10])
        availability = np.array([False,True,True,True])
        left,right = proximity(move,rank,rank,rank,availability,~availability)
        np.testing.assert_array_equal(left,[0])
        np.testing.assert_array_equal(right,[1])
        base = np.linspace(-1,1,20)
        adjusted = stock_variant(base,np.repeat([1,2],10),np.tile(np.arange(5),4))
        self.assertGreater(np.abs(adjusted-base).max(),0.)
        records = table("stock_day")
        valid = records[records.pairs>0]
        self.assertTrue((valid.pairs>=valid.controls).all() and (valid.total>=valid.pairs).all())
        self.assertTrue((valid.move_error<=.01+1.e-12).all() and (valid.rank_error<=.1+1.e-12).all())
        result,trigger = stock_summary(records)
        pd.testing.assert_frame_equal(result,table("stock_summary"),check_dtype=False)
        self.assertEqual(trigger,self.manifest["stock_trigger"])
        self.assertFalse(trigger)

    def test_train_gate(self):
        passed = []
        for name,row in self.summary.iterrows():
            g = self.folds[self.folds.model==name].set_index("period")
            r = g.loc[list(ROLL)]
            o = g.loc[list(OFFSETS)]
            for field in METRICS:
                equal(r[field].mean(),row[field])
            positive = all(r["delta_"+field].mean()>0 and (r["delta_"+field]>0).sum()>=2
                           for field in ("pooled","sparse12","long12"))
            extra = min(g.loc["frozen","delta_sparse12"],r.four.mean(),o.delta_pooled.mean(),
                        o.delta_long12.mean())>0
            if name.startswith("V21+") and name!="V21+pseudo08" and positive and extra:
                passed.append(name)
        self.assertEqual(passed,self.manifest["screened"])
        self.assertEqual(passed,self.summary.index[self.summary.train_screen].tolist())
        self.assertEqual(passed,[])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
