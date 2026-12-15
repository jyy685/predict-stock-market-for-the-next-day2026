"""Checks for time-safe postprocessing and archived row order."""

import unittest

import dispersion_v12 as dm
import numpy as np
import pandas as pd
import width_v13 as w
from threadpoolctl import threadpool_limits


class Scaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = dm.table(False)
        cls.hist = w.calibration_table(cls.day)

    def test_scope(self):
        np.testing.assert_array_equal(self.hist.index, np.arange(50, 250))
        self.assertTrue((self.hist.train_end <= self.hist.index - 2).all())
        x = self.hist.loc[100:149].drop(columns=["rate", "stock_slope", "train_end"])
        with self.assertRaises(ValueError):
            w.fit_scale(self.hist.loc[:99], x)
        with self.assertRaises(ValueError):
            w.fit_scale(self.hist.loc[:98], x.assign(rate=1.0))
        with self.assertRaises(ValueError):
            w.fit_scale(self.hist.iloc[:10], x)
        with self.assertRaises(ValueError):
            w.historical(100, 99, 149, self.day)
        with self.assertRaises(ValueError):
            w.historical(100, 100, 275, self.day)

    def test_same_order(self):
        x, s, d, _ = w.historical(100, 100, 149, self.day)
        variants, _ = w.variants(self.hist.loc[:98], x, s, d)
        self.assertEqual(len(variants), 10)
        for current in variants.values():
            for date in range(100, 150):
                a, b = s[d == date], current[d == date]
                self.assertAlmostEqual(a.mean(), b.mean(), places=11)
                self.assertTrue((np.diff(b[np.argsort(a)]) >= -1e-12).all())

    def test_width_record(self):
        summary = pd.read_csv(w.OUT / "summary.csv")
        self.assertEqual(len(summary), 10)
        self.assertFalse(summary.checks.any())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
