"""Small exact checks for V24 pair utilities, timing and exposure limits."""
import unittest

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

import pair_market_v24 as pm
import review_v24 as review


def synthetic(n=49, size=12):
    rng = np.random.default_rng(124)
    d = np.repeat(np.arange(50, 50+n), size)
    y = np.hstack([(rng.permutation(size)<rng.integers(2, size-1)) for _ in range(n)]).astype(float)
    s = np.repeat(rng.normal(0, 0.3, size=n), size) + rng.normal(0, 0.1, size=len(d))
    z = pd.DataFrame(rng.normal(size=(n, len(pm.COLS))), index=np.unique(d), columns=pm.COLS)
    return z, d, y, s


def exact(d, y, s, p, movement):
    result = np.zeros(len(p.i))
    for k, (i, j) in enumerate(zip(p.i, p.j)):
        first, second = d==p.days[i], d==p.days[j]
        positive = s[first & (y==1)][:, None]-s[second & (y==0)][None, :]
        negative = s[first & (y==0)][:, None]-s[second & (y==1)][None, :]
        result[k] = (ndtr((positive+movement[k])/pm.NOISE).sum()
                     - ndtr((negative+movement[k])/pm.NOISE).sum())
    return result.sum()/p.normalizer


class PairChecks(unittest.TestCase):
    def test_eligible_pairs_and_full_inversion_cost(self):
        _, d, y, s = synthetic()
        p, _ = pm.DatePairs.make(d, y, s)
        self.assertEqual(len(p.i), 703)
        self.assertTrue(np.all(p.days[p.j]-p.days[p.i]>=12))
        np.testing.assert_array_equal(p.signed, p.positives[p.i]*p.count[p.j]-p.count[p.i]*p.positives[p.j])
        masks = review.categories(p.days, p.rate)
        self.assertEqual(masks["far"].sum(), 2*703)
        self.assertEqual(masks["short"].sum()+masks["far"].sum(), 49*48)

    def test_stock_pairs_against_direct_counts(self):
        _, d, y, s = synthetic(16)
        p, idx = pm.DatePairs.make(d, y, s)
        delta = np.linspace(-0.15, 0.15, len(p.i))
        # Exact grid-centered stock residuals give equality to roundoff.
        integer = np.tile(np.arange(12)-5.5, 16)*0.01
        scores = p.market[idx]+integer
        empirical = pm.Utility.empirical(p, idx, y, scores)
        self.assertAlmostEqual(empirical.value_grad(delta)[0], exact(d, y, scores, p, delta), places=11)
        # For off-grid observations interpolation gives a bounded approximation.
        approx = pm.Utility.empirical(p, idx, y, s)
        bound = 0.25*(pm.STEP/pm.NOISE)**2*0.25
        den = (p.positives[p.i]*(p.count-p.positives)[p.j] +
               p.positives[p.j]*(p.count-p.positives)[p.i]).sum()
        self.assertLess(abs(approx.value_grad(delta)[0]-exact(d, y, s, p, delta)), bound*den/p.normalizer)

    def test_collapsed_equals_no_dispersion(self):
        _, d, y, s = synthetic(18)
        p, idx = pm.DatePairs.make(d, y, s)
        collapsed = pm.Utility.collapsed(p)
        stock = pm.Utility.empirical(p, idx, y, p.market[idx])
        delta = np.linspace(-pm.CAP, pm.CAP, len(p.i))
        for a, b in zip(collapsed.value_grad(delta), stock.value_grad(delta)):
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)

    def test_objective_gradient(self):
        frame, d, y, s = synthetic(19)
        pairs, idx = pm.DatePairs.make(d, y, s)
        x = frame.to_numpy()
        beta = np.arange(x.shape[1])/30
        for utility in [pm.Utility.collapsed(pairs), pm.Utility.empirical(pairs, idx, y, s)]:
            def objective(b):
                return pm.anchored_loss(b, x, pairs, utility, 0.0)
            grad = objective(beta)[1]
            h = 1e-6*np.eye(len(beta))
            actual = np.array([(objective(beta+v)[0]-objective(beta-v)[0])/2e-6 for v in h])
            np.testing.assert_allclose(grad, actual, atol=1e-8, rtol=0)

    def test_cutoff_and_isolated_scoring(self):
        frame, d, y, s = synthetic()
        model = pm.PairMarket.fit(100, frame, d, y, s)
        for origin in [99, 101, 250, 275]:
            with self.assertRaises(ValueError):
                pm.PairMarket.fit(origin, frame, d, y, s)
        new = frame.set_axis(np.arange(100, 149))
        result = model.shifts(new)
        np.testing.assert_allclose(model.shifts(new.loc[[120]]), result.loc[[120]], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result["reverse"], -result["stock_cost"])
        self.assertLessEqual(abs(result.to_numpy()).max(), pm.CAP)
        for bad in [frame, new.assign(label=1), new.assign(rate=0.5), new.rename(index={100: 99}),
                    new.set_axis(np.arange(260, 309))]:
            with self.assertRaises(ValueError):
                model.shifts(bad)

    def test_ineligible_label_history(self):
        _, d, y, s = synthetic()
        with self.assertRaises(ValueError):
            pm.DatePairs.make(d+200, y, s)
        with self.assertRaises(ValueError):
            pm.DatePairs.make(d, np.zeros_like(y), s)
        with self.assertRaises(ValueError):
            pm.DatePairs.make(d[::-1], y, s)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
