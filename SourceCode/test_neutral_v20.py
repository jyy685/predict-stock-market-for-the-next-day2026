"""V20 all-pairs, constraints, boundaries and out-of-sample invariance."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import neutral_v20 as n


def panel(start, stop, size=30):
    rng = np.random.default_rng(197+start)
    dates = np.repeat(np.arange(start, stop), size)
    rows = pd.DataFrame(dict(sample_id=np.arange(len(dates))+100*start, date_enc=dates,
                             Stk_enc=np.tile(np.arange(size), stop-start)))
    rows[n.RAW] = rng.random((len(dates), len(n.RAW))).astype(np.float32)
    rows["v_lag"] = rng.integers(0, 2, size=len(dates))
    y = np.hstack([rng.permutation(np.arange(size)) < rng.integers(3, size-2) for _ in range(stop-start)])
    return rows, y.astype(float)


def reference(obs):
    ref = obs.keys[["sample_id", "date_enc"]].copy()
    ref["nongraph"] = np.random.default_rng(123).normal(size=len(obs.keys))
    return ref


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, cls.labels = panel(0, 250)
        cls.train = n.prepare(rows)
        cls.early = cls.train.cut(0, 98)
        cls.y = cls.labels[:len(cls.early.keys)]
        cls.model = n.NeutralRanker.fit(cls.early, cls.y, 100)

    def test_exact_pair_loss(self):
        rng = np.random.default_rng(77)
        for size in [7, 21, 32]:
            x = rng.normal(size=(size, 8))
            y = np.arange(size)%2
            g, q = n.pair_moments(x, y)
            pairs = (x[y==1][:, None, :] - x[y==0][None, :, :]).reshape(-1, 8)
            np.testing.assert_allclose(g, pairs.mean(0), rtol=0, atol=1e-12)
            np.testing.assert_allclose(q, pairs.T@pairs/len(pairs), rtol=0, atol=1e-12)
            w = rng.normal(size=8)
            self.assertAlmostEqual(1-2*w@g+w@q@w, np.mean((1-pairs@w)**2), places=10)

    def test_constraint_and_redundancy(self):
        frame = self.model.audit.set_index("model")
        self.assertLess(frame.loc[["neutral", "stable"], "max_cov"].max(), 1e-9)
        self.assertLessEqual(frame.loc["stable", "sd_gap"], frame.loc["neutral", "sd_gap"])
        d = np.ones((5, 2))
        beta = n.solve(np.eye(5), np.arange(5), d)
        np.testing.assert_allclose(d.T@beta, 0, rtol=0, atol=1e-10)

    def test_boundaries(self):
        for origin in [99, 101, 251, 274, 275]:
            with self.assertRaises(ValueError):
                n.NeutralRanker.fit(self.early, self.y, origin)
        with self.assertRaises(ValueError):
            self.model.rank(self.train.cut(99, 102))
        rows, _ = panel(100, 102)
        for col in ["label", "rate"]:
            with self.assertRaises(ValueError):
                n.prepare(rows.assign(**{col: 1}))

    def test_single_snapshot_and_controls(self):
        rows, _ = panel(100, 104)
        obs = n.prepare(rows)
        day = n.prepare(rows.loc[rows.date_enc==101])
        ref = reference(obs)
        a = self.model.predict(obs, ref.iloc[::-1], controls=True)
        b = self.model.predict(day, ref[ref.date_enc==101], controls=True)
        for name in a.columns:
            np.testing.assert_allclose(a.loc[a.date_enc==101, name], b[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.model.rank(obs)[rows.date_enc==101], self.model.rank(day),
                                   rtol=0, atol=1e-12)
        for malformed in [ref.assign(label=2), ref.assign(sample_id=2), ref.assign(date_enc=1),
                          ref.assign(nongraph=0), ref.iloc[:10]]:
            with self.assertRaises(ValueError):
                self.model.predict(obs, malformed)

    def test_final_api_with_synthetic_dates(self):
        final = n.NeutralRanker.fit(self.train, self.labels, 275)
        synthetic, _ = panel(275, 293)
        obs = n.prepare(synthetic)
        ref = reference(obs)
        pred = final.predict(obs, ref)
        with self.assertRaises(ValueError):
            final.rank(obs.cut(275, 291))
        with self.assertRaises(ValueError):
            self.model.rank(obs)
        for k in n.CANDIDATES:
            for agg in ["mean", "std"]:
                np.testing.assert_allclose(pred.groupby("date_enc")[k].agg(agg),
                                           ref.groupby("date_enc").nongraph.agg(agg),
                                           rtol=0, atol=1e-10)

    def test_matched_control(self):
        rng = np.random.default_rng(17)
        bins = rng.integers(0, 30, size=1000)
        ix = n.matched_permutation(bins, 1)
        np.testing.assert_array_equal(bins[ix], bins)
        np.testing.assert_array_equal(np.sort(ix), np.arange(len(ix)))
        self.assertGreater(np.mean(ix!=np.arange(len(ix))), 0.9)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
