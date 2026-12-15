"""Run with python -B SourceCode/test_network_v15.py after the V15 validation report."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import factors_v15 as factors
import links_v15 as links
import network_v15 as net


class SnapshotTest(unittest.TestCase):
    def test_contrast_excludes_self_nonpeer_and_missing(self):
        # Recipient zero. Neighbor 1 is up, non-neighbor 2 is down, 3 has missing sign.
        a = np.array([1., 1., -1., 0., -1.])[:, None]
        valid = (a != 0.).astype(float)
        sector = np.array([0, 0, 0, 0, 1])
        adj = csr_matrix(([1., 1.], ([0, 1], [1, 0])), shape=(5, 5))
        c, visible = links.contrast(a, valid, adj, sector, pc=0)
        self.assertEqual(c[0, 0], 2.)
        self.assertFalse(visible[2:, 0].any())
        a[0, 0] = -1.
        adjusted, _ = links.contrast(a, valid, adj, sector, pc=3.)
        self.assertEqual(adjusted[0, 0], .5)
        self.assertEqual(adjusted[4, 0], 0.)

    def test_temporal_orientation(self):
        response = np.array([[1., -1., 1., 1., 0.]])
        earlier = np.array([[0., 1., -1., 1., 1.]])
        w = np.ones_like(response)
        self.assertGreater(links.transfer(earlier, response, w), .9)
        self.assertLess(links.transfer(response, earlier, w), .3)

    def test_self_edge_removed(self):
        rng = np.random.default_rng(17)
        u, x = rng.normal(size=(13, 3)), rng.normal(size=(13, 5))
        adj = u @ u.T
        np.fill_diagonal(adj, 0.)
        np.testing.assert_allclose(factors.project(u, x), adj @ x, atol=1e-10)

    def test_no_future_labels(self):
        past = pd.DataFrame({"rate": .5}, index=np.arange(99))
        active = pd.DataFrame(index=np.arange(100, 150))
        net.guard(past, active, 100)
        with self.assertRaises(ValueError):
            net.guard(past, active.assign(label=0), 100)
        with self.assertRaises(ValueError):
            net.guard(past.reindex(range(100)), active, 100)
        with self.assertRaises(ValueError):
            net.guard(past, active, 275)
        with self.assertRaises(ValueError):
            factors.fit_loadings(pd.DataFrame({"label": [0]}), 100)

    def test_regime_no_future_dependence(self):
        train = pd.DataFrame({"persistence": np.linspace(-.1, .1, 101)})
        obs = pd.DataFrame({"persistence": [-.2, .07, .22]})
        state = factors.regime(train, obs)
        np.testing.assert_allclose(state, [-1., 0., 1.], atol=1e-12)
        self.assertEqual(state[1], factors.regime(train, obs.iloc[[1]])[0])

    def test_unseen_firm(self):
        dates = np.repeat(np.arange(99), 3)
        rng = np.random.default_rng(151)
        a = pd.DataFrame(dict(date_enc=dates, Stk_enc=np.tile(np.arange(3), 99),
                              ret=rng.normal(size=len(dates)), size=0., degree=.1))
        cols, _, _ = factors.fit_loadings(a.loc[(a.Stk_enc != 1) | (a.date_enc <= 20)], 100)
        self.assertEqual(cols.to_list(), [0, 2])

    def test_pure_api_order_isolation_and_width(self):
        rng = np.random.default_rng(314)
        n = 20
        full = pd.DataFrame(dict(date_enc=np.repeat(np.arange(250), n),
                                 Stk_enc=np.tile(np.arange(n), 250),
                                 feature013=rng.normal(size=n*250)))
        model = factors.fit_tilt(full, pd.Series(rng.normal(size=250)))
        obs = pd.DataFrame(dict(date_enc=np.repeat([251, 252], n), Stk_enc=np.tile(np.arange(n), 2)))
        obs[links.FLAGS] = rng.integers(0, 2, size=(2*n, 5))
        y = rng.normal(size=2*n)
        p = pd.Series([-.1, .2], index=[251, 252])
        pred = factors.apply_tilt(model, obs, p, y)
        ix = rng.permutation(len(obs))
        np.testing.assert_allclose(factors.apply_tilt(model, obs.iloc[ix], p, y[ix]), pred[ix])
        np.testing.assert_allclose(factors.apply_tilt(model, obs.iloc[:n], p, y[:n]), pred[:n])
        for stat in (np.mean, np.std):
            np.testing.assert_allclose(stat(y.reshape(2,n), axis=1), stat(pred.reshape(2,n), axis=1))
        with self.assertRaises(ValueError):
            factors.apply_tilt(model, obs.assign(label=1), p, y)
        with self.assertRaises(ValueError):
            factors.apply_tilt(model, obs.assign(date_enc=obs.date_enc-1), p, y)


class ArchiveTest(unittest.TestCase):
    def test_metrics_and_tied_stock_ranks(self):
        for prefix in ["", "factor_"]:
            folds = pd.read_csv(net.OUT / (prefix + "folds.csv"))
            summary = pd.read_csv(net.OUT / (prefix + "summary.csv")).set_index("model")
            self.assertEqual(set(folds.period), set(net.dm.BLOCKS))
            self.assertTrue((folds.groupby("model").period.nunique() == 5).all())
            for col in ("pooled", "daily", "sparse12", "four"):
                avg = folds[folds.period.isin(net.TRAIN)].groupby("model")[col].mean()
                np.testing.assert_allclose(avg, summary.loc[avg.index, col], atol=1e-9, rtol=0)
            base = folds[folds.model == net.BASE].set_index("period")
            scores = (["level_analyst"] if prefix == "" else ["factor_level", "gated_real", "reversed_real"])
            for name in scores:
                node = folds[folds.model == name].set_index("period")
                np.testing.assert_allclose(node.daily, base.daily, rtol=0., atol=1e-10)


if __name__ == "__main__":
    unittest.main()
