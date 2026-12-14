"""V10 regression and invariance checks, run from the repository root."""
from itertools import combinations
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import candle_range as candle
import export_v10 as publish
import market_export as export
import market_v10 as v10
import snapshot_features as sf
import two_tower as tt
import width_bank as bank


class MarketChecks(unittest.TestCase):
    def test_candle_geometry(self):
        # Independently standardise three price ratios with known extrema.
        o = np.array([0., .4, .4, .5, .6, -.5, -.5, -.6, -.7, .3, -.4])
        h = np.maximum(o, 0.)
        l = np.minimum(o, 0.)
        h[-2:] += .3
        l[-2:] -= .2
        scaled = [(x - x.mean()) / x.std() for x in (o, h, l)]
        valid, high, low, body, u, v, stats = candle.geometry(*scaled)
        self.assertEqual(stats["invalid_count"], 0)
        self.assertEqual(valid.sum(), 10)
        for actual, truth in [(high, h), (low, -l), (body, -o), (u, h - np.maximum(o, 0.)),
                              (v, np.minimum(o, 0.) - l)]:
            np.testing.assert_allclose(actual, truth[valid] / o.std(), atol=1e-10)

    def test_bound_with_ties(self):
        old = np.array([0., 2., 2., 3., 4., 5.])
        new = np.array([2., 1., 1., 2., 4., 6.])
        upper = publish.bound(old, new)
        values = {}
        for count in [2, 3, 4]:
            scores = []
            for chosen in combinations(range(6), count):
                label = np.zeros(6)
                label[list(chosen)] = 1
                scores.append(roc_auc_score(label, new) - roc_auc_score(label, old))
            values[count] = max(scores)
        self.assertAlmostEqual(upper["bound_half"], values[3])
        self.assertAlmostEqual(upper["bound_30_70"], max(values.values()))

    def test_snapshot_isolation(self):
        raw = pd.read_parquet(sf.CACHE / "daily.parquet")
        extra = candle.features(["Train", "Test"]).drop(columns="usable")
        day = raw.join(extra).join(bank.features(["Train", "Test"]))
        train = day.loc[:249]
        future = day.loc[275:].drop(columns=v10.v6.OUTCOMES)
        with self.assertRaises(ValueError):
            v10.adjustments(train, day.loc[275:])
        with self.assertRaises(ValueError):
            v10.adjustments(train, day.loc[250:].drop(columns=v10.v6.OUTCOMES))
        batch = v10.adjustments(train, future)
        for k in future.index:
            item = v10.adjustments(train, future.loc[[k]])
            np.testing.assert_allclose(item.loc[k], batch.loc[k], rtol=0, atol=1e-12)
        self.assertLessEqual(batch.size_safe.abs().max(), .2)
        self.assertEqual(len(batch.columns), 40)

    def test_selection(self):
        record = json.loads(v10.RECORD.read_text(encoding="utf-8"))
        folds = record["folds"]
        with self.assertRaises(ValueError):
            v10.select(folds)
        self.assertEqual(v10.select({k: folds[k] for k in ("100", "150")})[0], record["picks"])
        self.assertIn("size_safe", record["v6_checks"]["eligible"])
        for key in ("100", "150", "200"):
            for metric in ("pooled", "sparse12"):
                self.assertGreater(folds[key]["size_safe"][metric], folds[key][v10.B][metric])
        self.assertNotIn("both_strata", record["v6_checks"]["eligible"])
        before = json.loads(v10.v9.RECORD.read_text(encoding="utf-8"))
        for key in v10.CONTROLS:
            for field, value in before["summary"][key].items():
                if field in record["summary"][key]:
                    self.assertAlmostEqual(record["summary"][key][field], value, places=10)

    def test_archived_exports(self):
        manifest = json.loads((v10.OUTPUT / "manifest.json").read_text(encoding="utf-8"))
        base = pd.read_csv(publish.jb.OUT / "Submission.csv").set_index("sample_id").label
        dates = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id").date_enc
        for key, expected in manifest["submissions"].items():
            path = v10.OUTPUT / f"Submission_V10_{key}.csv"
            self.assertEqual(export.sha256(path), expected["sha256"])
            data = pd.read_csv(path)
            tt.validate_submission(data, export.TEMPLATE)
            pred = data.set_index("sample_id").label
            np.testing.assert_array_equal(pred.index, base.index)
            np.testing.assert_array_equal(pred.groupby(dates).rank(), base.groupby(dates).rank())

    def test_size_control(self):
        frame = pd.read_csv(v10.OUTPUT / "size_controls.csv", index_col=0)
        self.assertEqual(len(frame), 23)
        metrics = pd.read_csv(v10.OUTPUT / "metrics.csv", index_col=0)
        np.testing.assert_allclose(frame.loc["size4"], metrics.loc["size_safe", frame.columns], atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
