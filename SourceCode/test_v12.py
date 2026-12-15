"""V12 identity, time-boundary, control and reproduction checks."""

import itertools
import json
import unittest
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v12 as review
import export_v12 as release
import gates_v12 as gates
import market_export as export
import numpy as np
import pandas as pd
import public_v12 as public
import report_v12 as report
import stock_v12 as stock
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


class TestDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = dm.table()

    def test_prediction_embargo_and_scope(self):
        x = self.day
        with self.assertRaises(ValueError):
            dm.forecast(x.loc[:99], x.loc[100:104].drop(columns=["rate", "positives"]))
        with self.assertRaises(ValueError):
            dm.forecast(x.loc[:98], x.loc[100:104])
        with self.assertRaises(ValueError):
            dm.forecast(x.loc[:98], x.loc[100:104].drop(columns="rate"))
        with self.assertRaises(ValueError):
            stock.rows(275)
        with self.assertRaises(ValueError):
            stock.fit_stock_models(pd.DataFrame({"date_enc": [99]}), pd.DataFrame({"date_enc": [100]}), 100)
        with self.assertRaises(ValueError):
            stock.fit_stock_models(
                pd.DataFrame({"date_enc": [98]}), pd.DataFrame({"date_enc": [100], "label": [1]}), 100
            )

    def test_same_prediction_without_later_dates(self):
        x = self.day
        obs = x.loc[100:149].drop(columns=["rate", "positives"])
        a, _ = dm.forecast(x.loc[:98], obs)
        b, _ = dm.forecast(x.loc[:98], obs.loc[[105]])
        for name in a:
            np.testing.assert_allclose(a[name].loc[105], b[name].loc[105], atol=1e-10, rtol=0)
            assert a[name].apply(lambda s: s.between(0, 1).all()).all()

    def test_conditional_identity(self):
        p = np.array([0.05, 0.2, 0.5, 0.61, 0.73, 0.99])
        u = p > 0.5
        a = abs(p - 0.5)
        _, conditional = dm.decompose(u.mean(), a.mean(), a[u].mean(), a[~u].mean())
        self.assertAlmostEqual(p.mean(), conditional)

    def test_date_balanced_weights(self):
        x = pd.DataFrame({"date_enc": [0, 0, 0, 1, 1, 1, 1], "label": [1, 0, 0, 1, 1, 1, 0]})
        x["w"] = stock.weights(x)
        np.testing.assert_allclose(x.groupby(["date_enc", "label"]).w.sum(), len(x) / 4)
        self.assertAlmostEqual(x.w.mean(), 1.0)

    def test_aggregated_day_auc_including_ties(self):
        p = np.array([1, 4, 3, 2])
        n = np.array([3, 5, 5, 4])
        sc = np.array([0.75, 0.12, 0.75, 0.4])
        y = np.concatenate([np.arange(b) < a for a, b in zip(p, n)])
        table = pd.DataFrame({"positives": p, "n": n})
        self.assertAlmostEqual(dm.pooled(table, sc), roc_auc_score(y, np.repeat(sc, n)))

    def test_cannot_correct_direction_when_sigma_fixed(self):
        rng = np.random.default_rng(dm.SEED)
        ids = np.repeat(np.arange(3), [20, 22, 31])
        b, u, v = rng.standard_normal((3, len(ids)))
        w = np.array([0.8, 0.7, 0.1])
        x = gates.mix(b, stock.unit(u, ids), stock.unit(v, ids), w, ids)
        sel = ids == 1
        single = gates.mix(
            b[sel], stock.unit(u, ids)[sel], stock.unit(v, ids)[sel], w[1:2], np.zeros(sel.sum(), int)
        )
        np.testing.assert_allclose(x[sel], single, atol=1e-10, rtol=0)
        for k in range(3):
            self.assertAlmostEqual(x[ids == k].mean(), b[ids == k].mean())
            self.assertAlmostEqual(x[ids == k].std(), b[ids == k].std())

    def test_margins_labels_and_ties(self):
        y = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        sc = np.ones(len(y))
        auc, lift = review.minority_stat(y, sc)
        self.assertEqual(auc, 0.5)
        self.assertAlmostEqual(lift, 0.0)
        self.assertEqual(review.minority_stat(y, y)[0], 1.0)
        self.assertAlmostEqual(review.minority_stat(y, y)[1], 0.7)
        self.assertAlmostEqual(review.minority_stat(1 - y, 1 - y)[1], 0.7)


class TestAudit(unittest.TestCase):
    def test_calendars(self):
        masks = review.sparse_four()
        self.assertEqual(len(masks), 2380)
        self.assertEqual(len(np.unique(masks, axis=0)), 2380)
        self.assertTrue((np.diff(np.where(masks)[1].reshape(-1, 4), axis=1) >= 12).all())
        self.assertEqual(sum(min(np.diff(d)) >= 12 for d in itertools.combinations(range(50), 4)), 2380)
        cases, left, right = public.schedules(20)
        np.testing.assert_array_equal(np.sort(np.c_[left, right], axis=1), cases)
        assert (np.diff(cases, axis=1) >= 12).all() and left.shape == (20, 5) and right.shape == (20, 13)

    def test_fractional_ties_and_row_splits(self):
        rng = np.random.default_rng(dm.SEED)
        y = rng.integers(0, 2, 300)
        is_public = rng.random(300) < 0.3
        for s in [rng.random(300), rng.integers(0, 7, 300), np.ones(300)]:
            a, b = public.split_auc(y, s, is_public)
            self.assertAlmostEqual(a, roc_auc_score(y[is_public], s[is_public]))
            self.assertAlmostEqual(b, roc_auc_score(y[~is_public], s[~is_public]))

    def test_records_and_ledger(self):
        result = json.loads(dm.RECORD.read_text(encoding="utf8"))
        for path, digest in result["files"].items():
            self.assertEqual(export.sha256(Path(path)), digest)
        self.assertEqual(export.sha256(dm.OUT / "pre_submission_20261215.csv"), report.FREEZE)
        release.verify_decision()
        data = pd.read_csv(release.DEST)
        self.assertEqual(export.tt.validate_submission(data, export.TEMPLATE)["rows"], 57138)
        self.assertEqual(data.sample_id.nunique(), 57138)
        self.assertEqual(result["reported"]["sha256"], export.sha256(release.DEST))
        self.assertAlmostEqual(result["reported"]["public_score"], 0.64564)

    def test_baseline_and_decomposition(self):
        summary = pd.read_csv(dm.OUT / "paired.csv", index_col="model")
        review.check_baseline(summary, True)
        gains = pd.read_csv(dm.OUT / "gain_attribution.csv")
        np.testing.assert_allclose(
            gains.pooled_delta, gains.within_contribution + gains.cross_contribution, atol=2e-10, rtol=0
        )
        ref = pd.read_csv(dm.OUT / "gate_comparison.csv", index_col="model").loc["market"]
        self.assertAlmostEqual(ref.delta_pooled, gains.pooled_delta.iloc[:3].mean())
        self.assertAlmostEqual(ref.delta_daily, gains.daily_delta.iloc[:3].mean())
        self.assertEqual(int(ref.wins), 3)
        self.assertEqual(int(ref.sparse_wins), 3)
        self.assertTrue(
            (summary.loc[["low_width", "high_width", "conditional", "old_width"], "delta_daily"] == 0).all()
        )
        self.assertFalse(any("oracle" in s for s in summary.index))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
