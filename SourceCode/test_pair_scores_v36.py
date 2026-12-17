import unittest
from itertools import combinations

import numpy as np
import pair_scores_v36 as p
from sklearn.metrics import roc_auc_score


class PairedTest(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(36)
        self.d = np.arange(13)
        self.y = []
        self.s = []
        for day in self.d:
            y = np.arange(day + 6) < 2 + day % 5
            self.y.append(y.astype(int))
            score = r.integers(0, 6, size=len(y))
            self.s.append(np.stack([score, score, 5 - score, r.normal(size=len(y))]))
        n = np.array([len(y) for y in self.y])
        ends = np.r_[0, n.cumsum()]
        y = np.concatenate(self.y)
        pos = np.array([a.sum() for a in self.y])
        self.full = p.Table(
            self.d,
            np.stack([p.metrics.compare_matrix(y, x, ends) for x in np.concatenate(self.s, axis=1)]),
            np.outer(pos, n - pos),
        )

    def test_projection_matches_enumerated_counts(self):
        def brute(days):
            totals = []
            count = 0.0
            for subset in combinations(days, 3):
                i = np.ix_(subset, subset)
                totals.append(np.array([w[i].sum() for w in self.full.wins]))
                count += self.full.den[i].sum()
            return np.sum(totals, axis=0) / count

        all_days, deleted = p.projected(self.full, 3)
        np.testing.assert_allclose(all_days, brute(self.d))
        for j in range(13):
            np.testing.assert_allclose(deleted[:, j], brute(np.delete(self.d, j)))

    def test_sampled_auc_matches_explicit_ties(self):
        draws = p.draw(13, 3, 4, 20, 271)
        values = self.full.samples(draws)
        self.assertGreaterEqual(np.diff(draws, axis=1).min(), 4)
        for i, subset in enumerate(draws[:5]):
            y = np.concatenate([self.y[t] for t in subset])
            scores = np.concatenate([self.s[t] for t in subset], axis=1)
            np.testing.assert_allclose(values[i], [roc_auc_score(y, s) for s in scores])
        with self.assertRaises(ValueError):
            p.draw(13, 5, 4, 100, 123)

    def test_known_linear_differences(self):
        baseline = np.array([0.42, 0.52, 0.74])
        forecasts, beta = p.forecast(self.full, baseline, 5, base=0)
        for f in forecasts.values():
            np.testing.assert_allclose(f[:, :2], 0, atol=1e-11)
        self.assertAlmostEqual(beta[2], -2.0, places=11)
        np.testing.assert_allclose(forecasts["linear"][:, 2], 1 - 2 * baseline)
        with self.assertRaises(ValueError):
            p.forecast(self.full, self.full.wins, 5, base=0)

    def test_constant_reference_and_panel_masks(self):
        table = p.Table(self.d, self.full.wins.copy(), self.full.den)
        table.wins[0] = table.den / 2
        pred, beta = p.forecast(table, np.array([0.53]), 3, base=0)
        np.testing.assert_allclose(beta, 0)
        np.testing.assert_allclose(pred["linear"], pred["count"])
        view = table.subset(self.d < 9)
        self.assertEqual(view.wins.shape, (4, 9, 9))
        with self.assertRaises(ValueError):
            table.samples(np.array([[1, 2, 2]]))


if __name__ == "__main__":
    unittest.main()
