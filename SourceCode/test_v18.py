"""V18 test additive synthesis and window guard."""

import unittest

import numpy as np
import paired_v18 as pair
import pandas as pd
import stock_v12 as st


class Checks(unittest.TestCase):
    def test_moments(self):
        rng = np.random.default_rng(13)
        ids = np.repeat(np.arange(3), [30, 25, 40])
        base = rng.normal(size=len(ids)) + ids
        new = rng.normal(size=len(ids))
        np.testing.assert_allclose(pair.blend(base, new, ids, 0.0), base)
        for w in [0.25, 0.5, 1.0]:
            result = pair.blend(base, new, ids, w)
            for a, b in zip(st.center(base, ids)[::2], st.center(result, ids)[::2]):
                np.testing.assert_allclose(a, b, atol=1e-12)
        with self.assertRaises(ValueError):
            pair.blend(base, new, ids, 1.1)

    def test_contribution(self):
        d = pd.read_csv(pair.OUT / "groups.csv").set_index("group")
        summary = pd.read_csv(pair.OUT / "summary.csv").set_index("model")
        self.assertEqual(d.loc["all", "count"], 150)
        self.assertAlmostEqual(d.loc["all", "contribution"], summary.loc["paired", "pooled"])
        self.assertLess(summary.loc["paired", "val"], 0)
        self.assertFalse(summary.loc["paired", "checks"])


if __name__ == "__main__":
    unittest.main()
