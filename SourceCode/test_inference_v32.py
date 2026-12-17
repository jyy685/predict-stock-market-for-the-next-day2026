"""Read-only checks of the saved V32 predictions and the 80-pair diagnostic."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import evaluate_v32 as review
import inference_v32 as interface
import structure_v32 as structure
from review_v24 import TRAIN, SHIFTS, sha


class FrozenChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = pd.read_parquet("Train.parquet",columns=[*a.KEYS,*a.RAW,"label"],use_threads=False)
        cls.panel = panel.sort_values(a.KEYS[:2]).reset_index(drop=True)
        cls.keys = cls.panel[a.KEYS+["label"]]
        cls.daily = pd.read_csv(a.ROOT/"daily.csv")
        interface.locked()

    def test_one_day_api(self):
        errors = []
        for period,(origin,first,last) in TRAIN.items():
            frozen = interface.restore(origin)
            dates,_,base = review.chronology(period,self.keys)
            for date in [first,last]:
                obs = self.panel.loc[self.panel.date_enc==date,a.KEYS+a.RAW]
                raw = pd.Series(base[dates==date],index=obs.sample_id,name="V21")
                mixed = obs.sample(frac=1,random_state=1932)
                score = interface.predict_snapshot(frozen,mixed,raw.iloc[::-1]).reindex(raw.index)
                change = (score-raw).to_numpy()
                lookup = self.daily.loc[(self.daily.period==period)&(self.daily.date_enc==date)]
                expected = lookup["shift"].item()
                self.assertLess(np.ptp(change),1e-12)
                errors.append(np.max(abs(change-expected)))
        self.assertLess(max(errors),2e-8)
        print("Single-day API checked on 16 window endpoints. Max shift difference",max(errors))

    def test_reject_labels_or_misalignment(self):
        raw = self.panel.loc[self.panel.date_enc==100,a.KEYS+a.RAW].copy()
        frozen = interface.restore(100)
        ref = pd.Series(0.,index=raw.sample_id,name="V21")
        with self.assertRaises(ValueError):
            interface.predict_snapshot(frozen,raw.assign(label=1),ref)
        with self.assertRaises(ValueError):
            interface.predict_snapshot(frozen,raw,ref.iloc[:-1])
        with self.assertRaises(ValueError):
            interface.predict_snapshot(frozen,raw,ref.rename("probability"))
        with self.assertRaises(ValueError):
            interface.predict_snapshot(frozen,raw.assign(date_enc=99),ref)
        with self.assertRaises(ValueError):
            interface.restore(250)

    def test_symmetric_pairs(self):
        rng = np.random.default_rng(123)
        p,q = rng.integers(1,100,size=(2,50))
        weight = np.outer(p,q)
        delta = rng.integers(-2,3,size=(50,50))
        np.fill_diagonal(delta,0)
        info,detail,_ = structure.decompose(delta,weight)
        days = np.arange(50)
        fixed = np.subtract.outer(days,days)%12==0
        across = fixed & ~np.eye(50,dtype=bool)
        self.assertEqual(across.sum(),160)
        self.assertAlmostEqual(info["fixed_cross_weighted"],delta[across].sum()/weight[across].sum())
        self.assertAlmostEqual(info["fixed_all_weighted"],delta[fixed].sum()/weight[fixed].sum())
        self.assertAlmostEqual(info["fixed_all_equal"],detail.with_same.mean())
        self.assertAlmostEqual(info["add_same"]+info["equalize"],
                               info["equalize_first"]+info["add_same_second"])

    def test_saved_draws(self):
        record = json.loads((a.ROOT/"structure_record.json").read_text(encoding="utf8"))
        self.assertEqual(record["code_sha256"],sha(Path(structure.__file__)))
        self.assertEqual(record["design_sha256"],sha(a.ROOT/"structure_protocol.md"))
        for k,v in record["tables"].items():
            self.assertEqual(sha(a.ROOT/k),v)
        path = a.CACHE/"pairs_80.npz"
        self.assertEqual(sha(path),record["draws_sha256"])
        draws = pd.read_csv(a.ROOT/"structure_draws.csv")
        table = pd.read_csv(a.ROOT/"structure.csv").set_index("period")
        rng = np.random.default_rng(record["seed"])
        with np.load(path) as archive:
            for period in SHIFTS:
                chosen = archive[period]
                np.testing.assert_array_equal(chosen,structure.samples(rng,741))
                self.assertEqual(chosen.shape,(2000,80))
                self.assertTrue((np.diff(np.sort(chosen,axis=1),axis=1)>0).all())
                frag = draws.loc[draws.period==period]
                summary = table.loc[period]
                values = frag.numerator/frag.denominator
                np.testing.assert_allclose(values,frag.gain,atol=1e-12,rtol=0)
                self.assertAlmostEqual((values<summary.fixed_cross_weighted).mean()*100,
                                       summary.percentile_0_100,places=7)
                self.assertAlmostEqual((values>0).mean(),summary.positive,places=8)
                self.assertAlmostEqual(values.mean(),summary["mean"],places=10)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main()
