"""Analytic and noisy-data checks for the V25 diagnostic."""
import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_v25 as ev
import liquidity_v25 as liq
import market_export as export


class LiquidityTests(unittest.TestCase):
    def test_synthetic_sample(self):
        x=np.random.default_rng(26).normal(size=(200,11))
        data=pd.DataFrame((x-x.mean(0))/x.std(0),columns=liq.FIELDS).assign(date_enc=0)
        full=liq.moments(data)
        self.assertTrue(full["consistent"])
        self.assertAlmostEqual(full["implied"],full["liq_sd"])
        less=liq.moments(data.iloc[1:])
        self.assertEqual(less["single_like"],11)
        self.assertFalse(less["consistent"])
        with self.assertRaises(ValueError):
            liq.moments(data.assign(label=0))

    def test_guard(self):
        x=pd.DataFrame(np.arange(60).reshape(10,6),columns=liq.COLS)
        liq.predict(x.iloc[:5],x.iloc[6:])
        for future in (x.iloc[5:],x.iloc[6:].assign(consistent=True),x.iloc[6:].assign(label=0)):
            with self.assertRaises(ValueError):
                liq.predict(x.iloc[:5],future)

    def test_regrouping(self):
        a=pd.read_csv(liq.OUT/"decomposition.csv").groupby(["period","model"])
        b=pd.read_csv(liq.OUT/"folds.csv").set_index(["period","model"]).sort_index()
        np.testing.assert_allclose(a.weight.sum(),1,atol=2e-10,rtol=0)
        np.testing.assert_allclose(a.contribution.sum(),b.pooled,atol=3e-10,rtol=0)
        np.testing.assert_allclose(b[~b.index.get_level_values(1).str.startswith("only_")].daily,0.,atol=1e-9)
        self.assertTrue(set(ev.TRAIN_PERIODS).isdisjoint(ev.VALID_PERIODS))

    def test_locked(self):
        for name,key in json.loads((liq.OUT/"lock.json").read_text(encoding="utf-8")).items():
            self.assertEqual(export.sha256(Path(name)),key)
        report=pd.read_csv(liq.OUT/"summary.csv")
        self.assertFalse(report.passed.any())


if __name__=="__main__":
    unittest.main()
