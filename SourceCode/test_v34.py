"""V34 原始字段、日内分组、时序边界和归档的独立复核。"""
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

from calibrate_v34 import OUT, CACHE, MANIFEST, SEED, TRAIN, ROLL, OFFSETS, KEYS, RAW, VAL, raw, fit_zero
from style_v34 import snapshot, shuffle_weights, XCOLS
from model_v34 import validate, fit_predict, matched_dates, signed_ranks, CANDIDATES
from stock_v28 import historical
from train_v34 import hashes, PROTOCOL


def table(name):
    return pd.read_csv(OUT/(name+".csv"),dtype={"period":str},float_precision="round_trip")


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0)


class TestStyle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.days = table("Train_style").set_index("date_enc")
        cls.folds = table("folds")
        cls.summary = table("summary").set_index("model")
        cls.shifts = table("shifts")
        cls.fit = table("fit")
        with np.load(CACHE/"Train_style.npz") as f:
            cls.panel = dict(date=f["date"],label=f["label"])
            cls.null = f["null"]

    def test_manifest_and_input_names(self):
        self.assertEqual(self.manifest["frozen_hash"]["Results/V34/protocol.md"],PROTOCOL)
        for key in ("inputs","frozen_hash"):
            entries = self.manifest[key]
            self.assertEqual(hashes([Path(x) for x in entries]),entries)
        self.assertFalse(self.manifest["uses_test"] or self.manifest["uses_validation"])
        self.assertEqual(self.manifest["zero_calibration_last"],73)
        columns = pd.read_csv("Feature_dictionary.csv").set_index("feature_id")
        self.assertEqual(columns.loc[VAL,"original_name"].tolist(),["PE","PB","PCF","PS","mkt_value"])
        self.assertTrue(columns.loc[VAL,"frequency"].eq("daily").all())
        self.assertFalse(set(RAW).intersection(set(KEYS)|{"label"}))

    def test_anchor_recovery(self):
        rng = np.random.default_rng(SEED)
        old = np.exp(rng.normal(size=2500))
        move = rng.uniform(-.1,.1,len(old))
        new = old*(1+move)
        x = (old-old.mean())/old.std()
        y = (new-new.mean())/new.std()
        zero,err = fit_zero(x,y,move)
        equal(zero,-new.mean()/new.std())
        self.assertLess(err.max(),1.e-10)
        survey = table("calibration_days")
        self.assertEqual(len(survey),5*73)
        self.assertEqual(survey.day.max(),73)
        self.assertTrue((survey.below==0).all())
        self.assertTrue(survey.loc[survey.day<=36,"oos_error"].isna().all())
        self.assertTrue(survey.loc[survey.day>36,"oos_error"].notna().all())
        for _,row in table("calibration").iterrows():
            dates = survey[survey.field==row.field]
            equal(row.fit_k,dates.k.median())
            equal(row.first_k,dates.loc[dates.day<=36,"k"].median())

    def test_daily_weights_and_invariance(self):
        frame,_ = raw()
        k = table("calibration").fit_k.to_numpy()
        for day in (0,145,246):
            x = frame.loc[frame.date_enc==day,RAW]
            first,ctrl = snapshot(x,k,np.random.default_rng(SEED))
            other,ctrl2 = snapshot(x.sample(frac=1,random_state=SEED+day),k,np.random.default_rng(SEED))
            equal(list(first.values()),list(other.values()))
            equal(list(first.values()),self.days.loc[day,list(first)].to_numpy())
            np.testing.assert_array_equal(ctrl,ctrl2)
            if day==0:
                np.testing.assert_array_equal(ctrl,self.null[day])
            with self.assertRaises(ValueError):
                snapshot(x.assign(label=1),k,None)
        self.assertLess(self.days.weight_error.max(),1.e-8)
        self.assertLess(self.days.size_error.max(),1.e-8)
        equal(self.days.w_j,0.)
        equal(self.days.j_rms,1.)
        equal(self.days.w_rms,1.)
        self.assertTrue((self.days.eligible>=self.days.used).all())
        self.assertTrue((self.days.used>=self.days.used_all4).all())

    def test_training_boundaries(self):
        hist = self.days.loc[:98,XCOLS]
        obs = self.days.loc[100:149,XCOLS]
        y = self.days.loc[:98,"rate"]
        for past,now,t in ((self.days.loc[:99,XCOLS],obs,self.days.loc[:99,"rate"]),
                           (hist.assign(label=1),obs,y),(hist,obs.assign(date_enc=5),y),
                           (hist,obs,y.rename("future")),(hist,obs.rename(index={100:99}),y)):
            with self.assertRaises(ValueError):
                validate(past,now,t,"100")
        with self.assertRaises(ValueError):
            raw("unsupported")
        original = fit_predict(hist,obs,y,"100")
        mutated = obs.copy()
        mutated.iloc[1:] = obs.iloc[:0:-1].to_numpy()
        altered = fit_predict(hist,mutated,y,"100")
        for field in original[1]:
            equal(original[1][field][0],altered[1][field][0])

    def test_empirical_rank_and_pairs(self):
        equal(signed_ranks(np.array([2.,2.,3.,4.]),np.array([0.,2.,3.,5.])),[-1.,-.5,.25,1.])
        for key,(origin,a,b) in TRAIN.items():
            hist = self.days.loc[:origin-2]
            i,j = matched_dates(hist)
            self.assertTrue((j-i>=5).all())
            self.assertTrue((abs(hist.breadth.to_numpy()[i]-hist.breadth.to_numpy()[j])<=.1).all())
            self.assertTrue((abs(hist.momentum.to_numpy()[i]-hist.momentum.to_numpy()[j])<=.05).all())
            q = self.fit[self.fit.period==key]
            self.assertTrue(q.fit_end.eq(origin-2).all() and q.pairs.eq(len(i)).all())
            self.assertLess(q.projection_error.max(),1.e-9)
            self.assertLessEqual(origin-2,a-2)
            self.assertGreaterEqual(origin-2,73)
            rank = 2*(hist[["A","J","momentum"]].rank()-.5)/len(hist)-1
            for _,z in q[q.model.isin(CANDIDATES)].iterrows():
                fitted = (z.coef_constant+z.coef_breadth*hist.breadth+z.coef_abs*abs(hist.breadth-.5)
                          +z.coef_avg_prior*hist.avg_prior+z.coef_P_rank*rank.momentum
                          +z.coef_coverage*hist.complete)
                if z.model=="J":
                    fitted = fitted+z.coef_A_rank*rank.A
                residual = (rank[z.model]-fitted).to_numpy()
                dx = residual[i]-residual[j]
                dy = hist.rate.to_numpy()[i]-hist.rate.to_numpy()[j]
                equal(z.slope,.5*np.sum(dx*dy)/np.sum(dx*dx))

    def test_v21_and_exact_auc(self):
        f = self.folds
        self.assertEqual(len(f),13*7)
        self.assertEqual(set(f.period),set(TRAIN))
        self.assertFalse(f.duplicated(["period","model"]).any())
        self.assertTrue(f.loc[f.family=="shift","delta_daily"].eq(0.).all())
        self.assertTrue(f.loc[f.family=="independent","daily"].eq(.5).all())
        for key,(origin,a,b) in TRAIN.items():
            rows = self.shifts[self.shifts.period==key]
            np.testing.assert_array_equal(rows.date_enc,np.arange(a,b+1))
            block = historical(key,self.panel)
            ix = block["date"]-a
            y = block["label"]
            t = f[f.period==key].set_index("model")
            for tag in CANDIDATES:
                delta = rows["change_"+tag].to_numpy()
                equal(delta,np.clip(2*rows["score_"+tag],-.08,.08))
                score = block["base"]+delta[ix]
                equal(roc_auc_score(y,score),t.loc["V21+"+tag,"pooled"])
                sparse = [roc_auc_score(y[ix%12==j],score[ix%12==j]) for j in range(12)]
                equal(np.mean(sparse),t.loc["V21+"+tag,"sparse12"])
                equal(roc_auc_score(y,rows["score_"+tag].to_numpy()[ix]),t.loc[tag,"pooled"])

    def test_conditional_nulls_and_retraining(self):
        rng = np.random.default_rng(SEED)
        signal = np.r_[np.ones(5),np.zeros(7),np.ones(3)]
        shuffled = shuffle_weights(signal,np.array([7,8]),rng)
        self.assertTrue((shuffled[:,:7].sum(1)==5).all())
        self.assertTrue((shuffled[:,7:].sum(1)==3).all())
        self.assertGreater(len(np.unique(shuffled,axis=0)),20)
        all_draws = table("placebo_draws")
        report = table("placebo")
        self.assertEqual(len(all_draws),2*2*4*101)
        block = historical("100",self.panel)
        for tag in CANDIDATES:
            for metric in ("pooled","sparse12"):
                mask = (all_draws.model==tag)&(all_draws.metric==metric)
                matrix = all_draws[mask].pivot(index="period",columns="draw",values="delta")
                equal(matrix.loc[list(ROLL)].mean(),matrix.loc["rolling"])
                g = report[(report.model==tag)&(report.metric==metric)&(report.period=="rolling")].iloc[0]
                equal(g.observed,self.summary.loc["V21+"+tag,"delta_"+metric])
                self.assertEqual(g.wins,int((matrix.loc["rolling",1:]<g.observed).sum()))
            hist = self.days.loc[:98,XCOLS].copy()
            obs = self.days.loc[100:149,XCOLS].copy()
            hist[["A","J"]] = self.null[:99,0]
            obs[["A","J"]] = self.null[100:150,0]
            _,shifts,*_ = fit_predict(hist,obs,self.days.loc[:98,"rate"],"100")
            score = block["base"]+shifts[tag][block["date"]-100]
            delta = roc_auc_score(block["label"],score)-roc_auc_score(block["label"],block["base"])
            expected = all_draws[(all_draws.period=="100")&(all_draws.model==tag)
                                 &(all_draws.metric=="pooled")&(all_draws.draw==1)]
            equal(delta,expected.delta.iloc[0])

    def test_mechanism_partitions(self):
        for _,row in table("coverage_scope").iterrows():
            actual = self.folds[(self.folds.period==row.period)&(self.folds.model=="V21+"+row.model)]
            equal(row.inside_contribution+row.outside_contribution,actual.delta_pooled.iloc[0])
        self.assertEqual(len(table("zero_sensitivity")),500)
        for _,z in table("pressure").iterrows():
            days = self.days.loc[int(z["first"]):int(z["last"])]
            equal((days.raw-days.A).mean(),z.gap_mean)
            self.assertEqual(int((days.raw>days.A).sum()),z.raw_above_A)

    def test_decision(self):
        passed = []
        for name,row in self.summary.iterrows():
            f = self.folds[self.folds.model==name].set_index("period")
            r = f.loc[list(ROLL)]
            o = f.loc[list(OFFSETS)]
            for col in ("pooled","daily","cross","sparse12","long12"):
                equal(r[col].mean(),row[col])
            win = all(r["delta_"+metric].mean()>0 and (r["delta_"+metric]>0).sum()>=2
                      for metric in ("pooled","sparse12","long12"))
            extra = min(r.four.mean(),f.loc["frozen","delta_sparse12"],
                        o.delta_pooled.mean(),o.delta_long12.mean())>0
            if (name in ("V21+A","V21+J") and win and extra and row.placebo_wins>=90
                    and row.sparse_placebo_wins>=90):
                passed.append(name)
        self.assertEqual(passed,self.summary.index[self.summary.train_screen].tolist())
        self.assertEqual(passed,self.manifest["screened"])
        self.assertEqual(passed,[])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
