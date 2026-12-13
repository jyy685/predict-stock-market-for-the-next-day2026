"""Run from project root: python -B SourceCode/test_market_v5.py"""
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import two_tower as tt
from market_audit import large_pairs
from market_evaluation import block_metrics, calibrate, select
from market_export import MARKET, MODEL, RESULT, TEMPLATE, sha256
from market_models import FOLLOWUP, Forecast
from snapshot_features import matched_permutation


class V5Tests(unittest.TestCase):
    def test_tied_market_scores(self):
        days = pd.DataFrame({"n": [3000, 3000], "rate": [.1, .9]})
        stats = large_pairs(days, np.array([0., 1e-15]), np.array([1., 0.]))
        self.assertEqual(stats["new_errors"], 0)
        self.assertEqual(stats["tied_to_wrong"], 1)

    def test_exact_auc_with_ties_and_sparse_dates(self):
        dates = np.repeat(np.arange(24), 4)
        y = np.tile([0, 1, 1, 0], 24)
        score = np.random.default_rng(108).integers(0, 4, len(y))
        m, wins, pairs, _, daily = block_metrics(y, dates, score)
        self.assertAlmostEqual(m["pooled"], roc_auc_score(y, score))
        self.assertEqual(pairs.sum(), y.sum() * (len(y) - y.sum()))
        self.assertTrue((wins <= pairs).all())
        self.assertAlmostEqual(daily[2], roc_auc_score(y[8:12], score[8:12]))
        for gap in (6, 9, 12):
            direct = [roc_auc_score(y[dates % gap == i], score[dates % gap == i]) for i in range(gap)]
            self.assertAlmostEqual(m[f"sparse{gap}"], np.mean(direct))

    def test_graph_permutation(self):
        rng = np.random.default_rng(42)
        sector = np.repeat(np.arange(4), 120)
        size = rng.uniform(-.5, .5, len(sector))
        degree = rng.integers(1, 80, len(sector))
        perm = matched_permutation(sector, size, degree, False, rng)
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(sector)))
        np.testing.assert_array_equal(sector[perm], sector)
        buckets = np.floor((size + .5) * 3)
        np.testing.assert_array_equal(buckets[perm], buckets)
        self.assertGreater(np.mean(perm != np.arange(len(sector))), .5)

    def test_calibration_and_training_boundary(self):
        x = np.linspace(-1, 1, 100)
        y = np.tile([0, 1], 50)
        a, b = calibrate(x, y)
        self.assertGreater(b, 0)
        self.assertAlmostEqual(roc_auc_score(y, x), roc_auc_score(y, expit(a + b*x)))
        with self.assertRaises(AssertionError):
            Forecast().fit(pd.DataFrame(index=[250]), pd.DataFrame({"date_enc": [250]}))

    def test_replay_decision(self):
        record = json.loads(Path("experiments/market_v5.json").read_text(encoding="utf-8"))
        frozen = {k: v for k, v in record["summary"].items() if k not in FOLLOWUP}
        self.assertEqual(select(frozen)["eligible"], record["decision"]["initial"]["eligible"])
        selected = select(record["summary"])["selected"]
        self.assertEqual(selected, record["decision"]["selected"])
        payload = joblib.load(MARKET)
        self.assertEqual(payload["selected"], selected)
        self.assertEqual(payload["model"].cutoff, 249)
        self.assertGreater(payload["calibration"][selected]["slope"], 0)

    def test_files_and_probabilities(self):
        meta = json.loads((RESULT / "manifest.json").read_text(encoding="utf-8"))
        for name, digest in meta["models_sha256"].items():
            self.assertEqual(sha256(MODEL / name), digest)
        with ZipFile(MODEL / "v6_controls.zip") as archive:
            self.assertEqual(len(archive.namelist()), 9)
            self.assertIsNone(archive.testzip())
        path = RESULT / "Submission.csv"
        self.assertEqual(sha256(path), meta["submission"]["sha256"])
        table = pd.read_csv(path)
        self.assertEqual(tt.validate_submission(table, TEMPLATE)["rows"], 57138)
        self.assertTrue(table.sample_id.is_unique)


if __name__ == "__main__":
    unittest.main(verbosity=2)
