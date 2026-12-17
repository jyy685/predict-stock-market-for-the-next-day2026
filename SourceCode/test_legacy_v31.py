import unittest

import legacy_v31 as l
import numpy as np
import pandas as pd
import stock_v12 as st


class LegacyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(171)
        self.ids = np.repeat(np.arange(4), 50)
        self.raw = rng.normal(size=(4, 200))
        self.raw[0] = self.raw[0] * 0.07 + np.array([-0.8, -0.3, 0.3, 0.8])[self.ids]

    def test_recovery_and_slices(self):
        base, up, down, g = self.raw
        scores = l.groups(base, up, down, g, self.ids)
        z = st.unit(scores["new_network"], self.ids)
        np.testing.assert_allclose(l.standardized(base, scores["replay"], self.ids), z, atol=1e-12)
        np.testing.assert_allclose(st.unit(scores["pooled"], self.ids), st.unit(g, self.ids), atol=1e-12)
        ref = l.groups(base[:50], up[:50], down[:50], g[:50], self.ids[:50])
        for k, p in scores.items():
            np.testing.assert_allclose(p[:50], ref[k], atol=1e-12)
            for a, b in zip(st.center(p, self.ids)[::2], st.center(base, self.ids)[::2], strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12)

    def test_no_legacy_position_for_main(self):
        q = self.raw.copy()
        for i in range(4):
            q[0, 50 * i : 50 * (i + 1)] = q[0, 50 * i : 50 * (i + 1)][::-1]
        a, b = (l.groups(*inputs, self.ids) for inputs in (self.raw, q))
        for k in ("new_network", "fixed", "pooled", "pooled_half"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-12)
        for k in ("replay", "legacy25"):
            self.assertGreater(np.std(a[k] - b[k]), 0.001)

    def test_guard_before_training(self):
        p = pd.DataFrame(dict(date_enc=[1], label=[0]))
        x = pd.DataFrame(dict(date_enc=[5]))
        with self.assertRaises(ValueError):
            l.new_scores(p, x.assign(label=0), np.ones(1), 5, x, x, x, x)
        with self.assertRaises(ValueError):
            l.new_scores(p, x, np.ones(1), 5, x, x, x, x.assign(rate=0.5))
        with self.assertRaises(ValueError):
            l.standardized(self.raw[0], -self.raw[0], self.ids)


if __name__ == "__main__":
    unittest.main()
