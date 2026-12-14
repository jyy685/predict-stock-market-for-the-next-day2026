"""Focused checks for the new snapshot, retrieval and export paths."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd

import market_export as export
import snapshot_features as sf
import breadth_confirmation as confirmation
from diffusion_features import build, distribution
from regime_models import CANDIDATES, confirmed_trend, regimes
from regime_v6 import EXPERIMENT, MODEL, RESULT, decision
from two_tower import validate_submission


class RegimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.calibration = joblib.load(MODEL)
        day, cls.rows = sf.build(test_only=True)
        cls.day = day.join(build(test_only=True), validate="1:1")

    def test_single_transition_spike(self):
        # The last transition is positive, the previous three are independent.
        a = np.array([1., 1., -1., -1.])
        b = np.array([1., -1., 1., -1.])
        rows = pd.DataFrame({"s0": a, "s1": a, "s2": b, "s3": a, "s4": b})
        self.assertEqual(confirmed_trend(rows, np.zeros(4, int))[0], 0.)
        rows["s2"] = a
        self.assertEqual(confirmed_trend(rows, np.zeros(4, int))[0], 1.)

    def test_snapshot_isolation(self):
        obs = self.day.loc[275:277]
        rows = self.rows[self.rows.date_enc.between(275, 277)]
        rank = np.random.default_rng(43).normal(size=len(rows))
        batch = self.model.predict(obs, rows, rank)
        keep = rows.date_enc == 276
        alone = self.model.predict(obs.loc[[276]], rows[keep], rank[keep])
        for key in CANDIDATES:
            np.testing.assert_allclose(batch[key][keep], alone[key], rtol=0, atol=1e-10)
        np.testing.assert_allclose(regimes(obs).sum(1), 1.)
        with self.assertRaises(ValueError):
            self.model.predict(obs.assign(rate=.5), rows, rank)

    def test_train_only_and_historical_neighbors(self):
        self.assertEqual(self.model.v5.cutoff, 249)
        np.testing.assert_array_equal(self.model.distribution.dates, np.arange(250))
        with self.assertRaises(ValueError):
            self.model.distribution.predict(self.day.loc[[275]].rename(index={275: 250}))
        for key in CANDIDATES:
            self.assertGreater(self.calibration[key]["slope"], 0)

    def test_unchanged_distribution_under_row_reordering(self):
        frame = sf.raw_panel("Test").iloc[:800]
        for first, second in zip(distribution(frame), distribution(frame.iloc[::-1])):
            np.testing.assert_allclose(first, second, atol=1e-12, rtol=0)

    def test_selection_and_checksums(self):
        experiment = json.loads(EXPERIMENT.read_text(encoding="utf-8"))
        self.assertEqual(decision(experiment["summary"]), experiment["decision"])
        manifest = json.loads((RESULT / "manifest.json").read_text(encoding="utf-8"))
        for path in (MODEL, export.RANKER):
            self.assertEqual(export.sha256(path), manifest["model_files"][path.as_posix()])
        for key in CANDIDATES:
            path = RESULT / key / "Submission.csv"
            data = pd.read_csv(path)
            self.assertTrue(data.sample_id.is_unique)
            self.assertEqual(validate_submission(data, export.TEMPLATE)["rows"], 57138)
            self.assertEqual(export.sha256(path), manifest["submissions"][key]["sha256"])

    def test_market_alignment_and_missing_flags(self):
        stable = np.array([1., 1., 1., -1., 0.])
        rows = pd.DataFrame({f"s{k}": np.r_[stable, stable * (-1)**k] for k in range(5)})
        ids = np.repeat([0, 1], 5)
        alignment, agree, _, today = confirmation.market_evidence(rows, ids, .5)
        np.testing.assert_allclose(today, [.25, .25])
        np.testing.assert_allclose(agree, [1., 0.])
        np.testing.assert_allclose(alignment, [.25 / .29, -.25 / .29])

    def test_two_fold_selection_and_market_only_change(self):
        result = json.loads(confirmation.EXPERIMENT.read_text(encoding="utf-8"))
        folds = result["folds"]
        first_two = {key: folds[key] for key in confirmation.DEVELOPMENT}
        choice, _ = confirmation.choose(first_two)
        self.assertEqual(choice, result["config"]["selected"])
        with self.assertRaises(ValueError):
            confirmation.choose(folds)
        for stats in folds.values():
            self.assertEqual(stats[choice]["daily"], stats["guard_combined"]["daily"])
        saved = json.loads((confirmation.RESULT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(export.sha256(confirmation.CONFIG), saved["config_sha256"])
        self.assertEqual(export.sha256(confirmation.RESULT / "Submission.csv"), saved["submission"]["sha256"])


if __name__ == "__main__":
    unittest.main()
