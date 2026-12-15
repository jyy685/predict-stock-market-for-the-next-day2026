"""Synthetic tests for V16 fitting, predictive isolation, and the final API."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import sensitivity_v16 as s


def synthetic(first, stop, n=16, seed=17):
    rng = np.random.default_rng(seed)
    d = np.repeat(np.arange(first, stop), n)
    ids = np.tile(np.arange(1, n+1), stop-first)
    frame = pd.DataFrame(dict(date_enc=d, Stk_enc=ids, sample_id=d*100+ids))
    for col in s.LAGS:
        frame[col] = np.tile(rng.permutation(np.arange(n)) % 2, stop-first)
    for col in s.FIELDS:
        frame[col] = rng.normal(size=len(d)).astype("float32")
    return frame


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = s.prepare(synthetic(0, 250))
        cls.labels = np.random.default_rng(555).integers(0, 2, len(cls.history.idx)).astype(float)
        cls.train = cls.history.cut(0, 98)
        cls.y = cls.labels[:len(cls.train.idx)]
        cls.m = s.Sensitivity.fit(cls.train, cls.y, 100)

    def test_embargo(self):
        for origin in (99, 101, 251, 274, 275):
            with self.assertRaises(ValueError):
                s.Sensitivity.fit(self.train, self.y, origin)
        with self.assertRaises(ValueError):
            self.m.components(self.history.cut(99, 101))
        with self.assertRaises(ValueError):
            s.Sensitivity.fit(self.history, self.labels, 250)

    def test_no_outcome_input(self):
        with self.assertRaises(ValueError):
            s.prepare(synthetic(100, 102).assign(label=0))
        with self.assertRaises(ValueError):
            s.prepare(synthetic(100, 102).assign(positives=2))
        obs = self.history.cut(100, 102)
        obs.day = obs.day.assign(rate=0.3)
        with self.assertRaises(ValueError):
            self.m.components(obs)

    def test_unseen_and_single_day(self):
        new = synthetic(100, 103)
        new.loc[new.Stk_enc==1, "Stk_enc"] = 1000
        obs = s.prepare(new)
        comp = self.m.components(obs)
        self.assertEqual((~comp["known"]).sum(), 3)
        for key in ["fitted", "direct", "shuffled"]:
            np.testing.assert_array_equal(comp[key][~comp["known"]], 0)
        day = new[new.date_enc==101]
        alone = s.independent(self.m, s.prepare(day))
        batch = s.independent(self.m, obs)
        for k in alone:
            np.testing.assert_allclose(alone[k], batch[k][new.date_enc==101], rtol=0, atol=1e-12)

    def test_stock_ridge(self):
        rng = np.random.default_rng(123)
        ix = rng.integers(0, 4, 100)
        x = rng.normal(size=(100, 3))
        y = rng.normal(size=100)
        w = rng.uniform(0.5, 1.5, size=100)
        coeff = s.stock_fit(ix, x, y, w, 5)
        for i in range(5):
            mask = ix==i
            weighted = x[mask].T * w[mask]
            gram = weighted @ x[mask] + np.diag(s.STOCK_L2)
            np.testing.assert_allclose(coeff[i], np.linalg.solve(gram, weighted @ y[mask]),
                                       rtol=0, atol=1e-12)

    def test_keyed_reference(self):
        obs = self.history.cut(100, 102)
        vec = np.random.default_rng(1).normal(size=len(obs.keys))
        base = obs.keys[["sample_id", "date_enc"]].assign(base=vec)
        result = s.predict(self.m, obs, base.iloc[::-1])
        expected = s.corrected(vec, obs.idx, self.m.components(obs))
        np.testing.assert_array_equal(result.sample_id, obs.keys.sample_id)
        np.testing.assert_array_equal(result.mix_beta, expected["mix_beta"])
        self.assertIn("raw_full", s.predict(self.m, obs))
        for bad in [base.assign(label=1), base.assign(base=1), base.assign(date_enc=10),
                    base.assign(sample_id=0), base.iloc[1:], base.assign(base=np.nan)]:
            with self.assertRaises(ValueError):
                s.predict(self.m, obs, bad)

    def test_final_branch_on_synthetic_data_only(self):
        final = s.Sensitivity.fit(self.history, self.labels, 275)
        inputs = synthetic(275, 293, seed=30)
        with self.assertRaises(AssertionError):
            s.prepare(inputs[inputs.date_enc<292])
        obs = s.prepare(inputs)
        with self.assertRaises(ValueError):
            final.components(obs.cut(275, 290))
        with self.assertRaises(ValueError):
            self.m.components(obs)
        with self.assertRaises(ValueError):
            final.components(self.history.cut(200, 249))
        rng = np.random.default_rng(15)
        base = rng.normal(size=len(inputs))
        mixed = s.corrected(base, obs.idx, final.components(obs))
        self.assertTrue({"mix_beta", "mix_full", "mix_half"}.issubset(mixed))
        mean, _, scale = s.center(base, obs.idx)
        for pred in mixed.values():
            m, _, sd = s.center(pred, obs.idx)
            np.testing.assert_allclose(mean, m, rtol=0, atol=1e-10)
            np.testing.assert_allclose(scale, sd, rtol=0, atol=1e-10)
        # For mix_beta standardizing the new signal removes its absolute magnitude.
        sign = np.sign(mean[obs.idx]) * final.components(obs)["fitted"][:, 1]
        z = 0.75*s.unit(base, obs.idx) + 0.25*s.unit(sign, obs.idx)
        expected = mean[obs.idx] + scale[obs.idx] * s.unit(z, obs.idx)
        np.testing.assert_allclose(expected, mixed["mix_beta"], rtol=0, atol=1e-10)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
