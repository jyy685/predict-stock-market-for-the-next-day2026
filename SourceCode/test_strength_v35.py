import unittest

import evaluate_v35 as report
import numpy as np
import pandas as pd
import stock_v12 as st
import strength_v35 as v


class SignalTest(unittest.TestCase):
    def test_symmetric_weights(self):
        mu = np.array([0.0, 0.5, 1.0, 3.0, 100.0])
        np.testing.assert_allclose(v.candidate(mu), v.candidate(-mu))
        self.assertEqual(v.candidate(mu)[0], 0.75)
        self.assertTrue(np.all(np.diff(v.candidate(mu)) < 0))
        self.assertAlmostEqual(v.candidate(mu)[-1], 0.25)

    def test_slices_and_invalid_weights(self):
        rng = np.random.default_rng(57)
        x, y = rng.normal(size=(2, 45))
        ids = np.repeat(np.arange(3), 15)
        mu, _, sd = st.center(x, ids)
        k = v.candidate(mu)
        z = v.core(x, y, ids, k)
        u, _, s = st.center(z, ids)
        np.testing.assert_allclose(u, mu)
        np.testing.assert_allclose(s, sd)
        np.testing.assert_allclose(v.core(x[:15], y[:15], ids[:15], k[:1]), z[:15])
        with self.assertRaises(ValueError):
            v.core(x, y, ids, k + 1)
        with self.assertRaises(ValueError):
            v.core(x, y, ids, k[:-1])

    def test_shift_controls_are_required(self):
        table = pd.DataFrame(
            dict(
                model=["limit", "shift1", "shift2", "shift3"],
                train_pass=True,
                wins=2,
                daily=[1.0, 0, 1.0, 1.0],
                rolling=[0.1, 0.3, 0.2, 0.4],
            )
        )
        self.assertFalse(report.qualify(table))
        table.loc[0, "rolling"] = 0.5
        self.assertTrue(report.qualify(table))
        table.loc[0, "wins"] = 1
        self.assertFalse(report.qualify(table))


if __name__ == "__main__":
    unittest.main()
