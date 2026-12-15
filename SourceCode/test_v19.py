"""V19. Synthetic denominator and held-out consistency checks."""

import unittest

import grid_v19 as g
import numpy as np
import pandas as pd
import price_v14 as p
from threadpoolctl import threadpool_limits


class Grid(unittest.TestCase):
    def test_minimal_denominator(self):
        close = np.array([1257.0, 814.0, 2000.0])
        last = np.array([1260.0, 808.0, 2000.0])
        o = np.array([1261.0, 820.0, 2000.0])
        h = np.array([1268.0, 824.0, 2000.0])
        l = np.array([1255.0, 802.0, 2000.0])
        ret = np.round(close / last - 1, 5)
        n = g.ticks(o / close - 1, h / close - 1, 1 - l / close, ret)
        np.testing.assert_array_equal(n, [1257, 407, 0])

    def test_shift_and_scale(self):
        data = np.arange(1600) * 0.001
        x, dx, align = g.grid(data)
        y, dy, _ = g.grid(2.0 * data - 3.0)
        np.testing.assert_array_equal(x, y)
        self.assertAlmostEqual(dx * 2, dy)
        self.assertEqual(align, 1.0)

    def test_snapshot_guards(self):
        x = p.raw("Train").iloc[:3169]
        a, stats = g.snapshot(x)
        self.assertGreater(stats["resolved"] / stats["valid"], 0.9)
        with self.assertRaises(ValueError):
            g.snapshot(x.assign(label=1))
        with self.assertRaises(ValueError):
            g.compare(a.assign(date_enc=250))

    def test_audit(self):
        data = pd.read_csv(g.OUT / "grid_audit.csv")
        self.assertEqual(data.date_enc.max(), 249)
        self.assertGreater(data.hits.sum() / data.n.sum(), 0.89)
        self.assertLess(data.permuted.sum() / data.n.sum(), 0.001)

    def test_pairs(self):
        pair = pd.read_csv(g.OUT / "pairs.csv")
        np.testing.assert_allclose(pair.total, pair.same + pair.cross, rtol=0, atol=2e-10)
        s = pd.read_csv(g.OUT / "summary.csv")
        self.assertEqual(len(s[s.model == "both"]), 2)
        self.assertTrue(s[s.model == "both"].checks.all())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
