"""Checks of V14 price inference, training boundaries, and matched controls."""

import unittest

import features_v14 as ft
import model_v14 as m
import numpy as np
import pandas as pd
import price_v14 as p
import stress_v14 as stress
from threadpoolctl import threadpool_limits


class Prices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = p.raw("Train")
        cls.obs = cls.train[cls.train.date_enc == 0]

    def test_algebra_and_anchors(self):
        for d in [0, 14, 158]:
            g = self.train[self.train.date_enc == d]
            g = g[(g.feature001 != 0) & (g.feature013 != 0)]
            o, r, flag = g[["feature001", "feature013", "up_lag0"]].to_numpy(float).T
            q = p.estimate(o, r, flag)
            ret, gap, intra = p.infer(o, r, q)
            np.testing.assert_allclose((1 + gap) * (1 + intra), 1 + ret, rtol=0, atol=1e-12)
            self.assertGreater(q["aligned"], 0.999)
            self.assertLess(abs(q["a"] / q["c"] - 1), 0.5)
            self.assertEqual(q["method"], "fractions" if d in (14, 158) else "open")
            if d == 0:
                self.assertGreater(np.sum(abs(gap) < 6e-6), 500)

    def test_synthetic_lattice(self):
        x = (np.arange(-1800, 1801, dtype=float) * 0.000227).astype(np.float32).astype(float)
        dx, align = p.spacing(x)
        self.assertAlmostEqual(dx, 0.000227, places=9)
        self.assertGreater(align, 0.999)
        with self.assertRaises(ValueError):
            p.spacing(np.ones(200))
        with self.assertRaises(ValueError):
            p.estimate(x, x, np.ones(len(x)))

    def test_snapshot_order(self):
        one, stats = ft.snapshot(self.obs)
        other, _ = ft.snapshot(self.obs.sample(frac=1, random_state=73))
        cols = ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW + ft.FRESH
        np.testing.assert_allclose(one[cols], other.sort_values("Stk_enc")[cols], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(one.sample_id, self.obs.sample_id)
        self.assertEqual(stats["date_enc"], 0)
        with self.assertRaises(ValueError):
            ft.snapshot(self.obs.assign(label=0))
        with self.assertRaises(ValueError):
            ft.snapshot(self.train.iloc[:5000])
        with self.assertRaises(ValueError):
            p.audit_snapshot(self.obs.assign(label=1), 0)

    def test_temporal_guards(self):
        a, b = pd.DataFrame({"date_enc": [97, 98]}), pd.DataFrame({"date_enc": [100, 101]})
        m.guard(a, b, 100)
        with self.assertRaises(ValueError):
            m.guard(a, b.assign(label=1), 100)
        with self.assertRaises(ValueError):
            m.guard(a + 1, b, 100)
        with self.assertRaises(ValueError):
            m.guard(a, b + 175, 100)
        with self.assertRaises(ValueError):
            m.guard(
                pd.DataFrame({"date_enc": np.arange(251)}),
                pd.DataFrame({"date_enc": np.arange(275, 293)}),
                275,
            )
        m.guard(
            pd.DataFrame({"date_enc": np.arange(250)}), pd.DataFrame({"date_enc": np.arange(275, 293)}), 275
        )

    def test_subsets(self):
        d, u, v = stress.sample_dates(np.random.default_rng(7), 225, 18, 100, 5)
        np.testing.assert_array_equal(d, np.sort(np.hstack((u, v)), axis=1))
        self.assertTrue((np.diff(d, axis=1) >= 12).all())
        self.assertLess(d.max(), 225)

    def test_archived_matches(self):
        t = pd.read_csv(p.OUT / "anchors_Train.csv")
        self.assertEqual(t.heldout.sum(), t.grid_heldout.sum())
        self.assertEqual(t.hough_c.isna().sum(), 1)
        self.assertLess(t.a_error.max(), 0.002)
        self.assertGreater(t.hits.sum(), 100 * t.null.sum())
        summary = pd.read_csv(p.OUT / "summary.csv", index_col="model")
        self.assertTrue(summary.loc["nongraph", "checks"])
        self.assertFalse(summary.loc["raw_price", "checks"])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
