"""Run after score_replay.py and score_followup.py in the repository root."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import score_followup as follow
import score_ledger as ledger
import score_matching as sm
import score_panels as sp
import score_replay as sr


class ReplayTests(unittest.TestCase):
    def test_calendar_constraints_and_determinism(self):
        for length, n, gap in [(50,18,2),(25,18,1),(25,2,12),(50,4,12),(100,8,12)]:
            dates = sm.calendars(length, n, gap, 128, sm.SEED)
            self.assertEqual(len(dates), len(np.unique(dates, axis=0)))
            self.assertTrue(dates.min()>=0 and dates.max()<length)
            self.assertTrue((np.diff(dates,axis=1)>=gap).all())
            np.testing.assert_array_equal(dates, sm.calendars(length,n,gap,128,sm.SEED))
        with self.assertRaises(ValueError):
            sm.calendars(50,18,12,128,0)

    def test_pair_count_matches_auc_with_ties(self):
        d = np.repeat(np.arange(5), 4)
        frame = pd.DataFrame(dict(date_enc=d, label=np.tile([0,1,0,1],5)))
        v = np.random.default_rng(9).integers(0,3,len(d))
        saved = sp.compact(frame, {"a":v, "b":-v})
        draws = np.array([[0,2,3],[1,2,4]])
        scores = sm.paired(saved["wins"],saved["pairs"],draws)
        for i, dates in enumerate(draws):
            mask = np.isin(d,dates)
            auc = roc_auc_score(frame.label[mask],v[mask])
            np.testing.assert_allclose(scores[i],[auc,1-auc],atol=1e-12)
        with self.assertRaises(ValueError):
            sm.paired(saved["wins"],saved["pairs"],np.array([[0,1,1]]))

    def test_history_and_embargo(self):
        obs = sm.states()
        a = np.arange(150,168)[None]
        pred, _, aux = sm.project(a,np.array([.6]),obs,[100],18,2,[])
        self.assertEqual(aux["previous_end"],148)
        self.assertAlmostEqual(pred["tie"][0,0],.6)
        for w in aux["weights"].values():
            np.testing.assert_allclose(w.sum(1),1.,atol=1e-12)
        with self.assertRaises(ValueError):
            sm.project(a-1,np.array([.6]),obs,[100],18,2,[])
        with self.assertRaises(ValueError):
            sm.project(a,np.array([.6]),obs.assign(rate=.9),[100],18,2,[])
        changed = obs.copy()
        changed.loc[168:] = 1e6
        again = sm.project(a,np.array([.6]),changed,[100],18,2,[])[0]
        for key in sm.METHODS:
            np.testing.assert_array_equal(again[key],pred[key])

    def test_excluding_family_and_future(self):
        x = np.full((12,len(sp.NAMES)),.01)
        y = x*.7
        lesson = sm.Lesson(150,198,x,y)
        first = sm.shrinkage([lesson],200,sm.B)
        width = sm.FAMILY=="width"
        y[:,width] = .9
        second = sm.shrinkage([lesson],200,sm.B)
        np.testing.assert_array_equal(first[width],second[width])
        self.assertTrue((second>=0.).all() and (second<=1.).all())
        self.assertGreater(second[0],first[0])
        with self.assertRaises(ValueError):
            sm.shrinkage([lesson],199,sm.B)
        with self.assertRaises(ValueError):
            sm.shrinkage([sm.Lesson(250,274,x,y)],300,sm.B)

    def test_archived_models_and_phases(self):
        table = sp.summary()
        np.testing.assert_allclose(follow.sparse_prior(275).mean(0),table["sparse"],atol=1e-12)
        frame = pd.read_csv(sp.OUT/"sensitivity.csv")
        fixed = frame[frame.model.isin(sp.TEN+sp.NEW+("V9",))]
        self.assertEqual(len(fixed),24)
        self.assertLess(fixed.within_contribution.abs().max(),1e-10)
        np.testing.assert_allclose(fixed.pooled_gain,fixed.cross_contribution,atol=1e-9)

    def test_order_and_coverage(self):
        scores = pd.read_csv(sp.ten.OUTPUT/"scored_models.csv",index_col=0).reported
        frame = pd.read_csv(sp.OUT/"historical.csv")
        grouped = frame.groupby("method")
        scores_check = pd.read_csv(sp.OUT/"historical_summary.csv",index_col=0)
        for name, group in grouped:
            for row in group.itertuples():
                prior = scores.iloc[:scores.index.get_loc(row.model)]
                self.assertEqual(row.reference,prior.idxmax())
                self.assertAlmostEqual(row.reference_score,prior.max())
            if name in sm.METHODS:
                hit = group.actual.between(group.lo,group.hi)
                self.assertAlmostEqual(hit.mean(),scores_check.at[name,"coverage"],places=7)
            self.assertAlmostEqual((group.forecast-group.actual).abs().mean(),
                                   scores_check.at[name,"mae"],places=7)

    def test_gate_and_seeds(self):
        cfg = json.loads(sr.RECORD.read_text(encoding="utf-8"))
        check = pd.read_csv(sp.OUT/"seeds.csv")
        by = check[check.seed==cfg["seed"]].groupby("protocol").mean()
        gate = cfg["decision"]
        gain = 1 - by.at["count","shrink"]/by.at["count","tie"]
        self.assertAlmostEqual(gain,gate["relative_mae_reduction"],places=6)
        passed = gain>=.05 and gate["count_wins"]>=2 and by.at["gap","change"]<=0
        self.assertEqual(gate["active"], "shrink" if passed else "tie")
        first = pd.read_csv(sp.OUT/"windows.csv")
        self.assertTrue((first.last_history+1 < first.origin).all())
        self.assertEqual(len(check),60)
        self.assertEqual(first.groupby("protocol").origin.nunique().to_dict(),dict(count=3,gap=3,frozen=1))

    def test_ledger_without_real_writes(self):
        frame = ledger.verify()
        actual = ledger.compare(frame)
        self.assertTrue(actual.same_daily_order.all())
        self.assertTrue((actual.rows==57138).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample.csv"
            result = ledger.record(frame,"agree",.61,path)
            self.assertAlmostEqual(result["gain"],.61-sr.REFERENCE_SCORE)
            with self.assertRaises(ValueError):
                ledger.record(frame,"agree",.61,path)
            with self.assertRaises(ValueError):
                ledger.record(frame,"size_safe",np.nan,path)
            self.assertEqual(len(pd.read_csv(path)),1)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
