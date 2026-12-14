"""Regression checks for V8 sampling, feature isolation, chronology and exports."""
import json
import unittest

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

import breadth_confirmation as bc
import context_rank as cr
import joint_blend as jb
import joint_rank as jr
import joint_v8 as v8
import market_evaluation as ev
import market_export as export
import snapshot_features as sf
import two_tower as tt


class JointRankTests(unittest.TestCase):
    def test_pair_protocol(self):
        dates = np.repeat(np.arange(12), 10)
        y = np.tile([0, 1], 60)
        p, q, audit = jr.sample_pairs(y, dates, 55, size=50000)
        self.assertTrue(np.all(y[p] > y[q]))
        self.assertAlmostEqual(audit["expected"], 11 / 12)
        self.assertGreater(audit["observed"], .9)
        a, b = cr.within_pairs(y, dates, 59, size=50000)
        self.assertTrue(np.all(y[a] > y[b]))
        np.testing.assert_array_equal(dates[a], dates[b])
        self.assertEqual(len(np.unique(dates[a[:12500]])), 12)
        with self.assertRaises(ValueError):
            jr.sample_pairs(y, dates + 250, 55)

    def test_schedules_and_exact_auc(self):
        selected = v8.schedules(size=10)
        self.assertEqual(selected.shape, (10, 18))
        self.assertTrue(np.all(np.diff(selected, axis=1) >= 12))
        rng = np.random.default_rng(16)
        dates = np.repeat(np.arange(50, 275), 6)
        y = np.tile([1, 0, 1, 0, 1, 0], 225)
        scores = rng.integers(0, 6, size=len(y))
        _, wins, pairs, _, _ = ev.block_metrics(y, dates, scores)
        for group in selected:
            ix = np.ix_(group - 50, group - 50)
            mask = np.isin(dates, group)
            self.assertAlmostEqual(wins[ix].sum() / pairs[ix].sum(), roc_auc_score(y[mask], scores[mask]))

    def test_features_are_snapshot_local(self):
        d = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:102].drop(columns=v8.OUTCOMES)
        d = d.join(cr.prices(["Train"]))
        r = pd.read_parquet(sf.CACHE / "rows.parquet", filters=[("date_enc", ">=", 100), ("date_enc", "<=", 102)])
        with self.assertRaises(ValueError):
            jr.augment(r)
        x = jr.augment(r.drop(columns="label"))
        focus = r.date_enc == 101
        solo = jr.augment(r[focus].drop(columns="label"))
        pd.testing.assert_frame_equal(solo, x[focus])
        ref = cr.prepare(d.loc[:98])
        for tag in ("mixed", "adaptive_price"):
            both, prior, _ = cr.features(d.loc[100:], x, ref, tag)
            single, small, _ = cr.features(d.loc[[101]], solo, ref, tag)
            np.testing.assert_allclose(both[focus], single, atol=1e-12, rtol=0)
            np.testing.assert_allclose(prior[focus], small, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            cr.features(d.assign(rate=0.), x, ref, "mixed")
        with self.assertRaises(ValueError):
            cr.run(d.loc[:100], x[~focus], r.label[~focus].to_numpy(), d.loc[[101]], solo)

    def test_controls_and_decision(self):
        rec = json.loads(jb.RECORD.read_text(encoding="utf-8"))
        self.assertEqual(rec["decision"]["eligible"], [rec["candidate"]])
        self.assertEqual(rec["candidate"], "v6c_trend")
        old = json.loads(bc.EXPERIMENT.read_text(encoding="utf-8"))
        for key in v8.CONTROLS:
            for field, v in old["summary"][key].items():
                self.assertAlmostEqual(rec["summary"][key][field], v, places=10)
        for period in ("100", "150", "200"):
            stat = rec["folds"][period][rec["candidate"]]
            self.assertGreater(stat["vs_guard_combined"]["loo_min"], 0.)

    def test_submissions(self):
        jb.predict(json.loads(jb.RECORD.read_text(encoding="utf-8")), verify=True)
        for directory in (v8.RESULT, jb.OUT):
            file = directory / "Submission.csv"
            saved = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(export.sha256(file), saved["submission"]["sha256"])
            data = pd.read_csv(file)
            self.assertEqual(len(data), 57138)
            tt.validate_submission(data, export.TEMPLATE)

    def test_rank_changes(self):
        path = sf.CACHE / "candidates" / "guard_combined.csv"
        if not path.exists():
            self.skipTest("Run market_v5.py --stage predict for the V5 local alternative")
        old = json.loads((export.RESULT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(export.sha256(path), old["local_alternatives"]["guard_combined"]["sha256"])
        data = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id")
        for key, file in [("v5", path), ("A", v8.RESULT / "Submission.csv"), ("B", jb.OUT / "Submission.csv")]:
            data[key] = logit(pd.read_csv(file).set_index("sample_id").label)
        self.assertFalse(data.isna().any().any())
        level = data.groupby("date_enc").mean()
        a, b = np.triu_indices(18, 1)
        base = level.v5.to_numpy()
        for key, expected in [("A", 11), ("B", 3)]:
            x = level[key].to_numpy()
            self.assertEqual(int(((x[a] - x[b]) * (base[a] - base[b]) < 0).sum()), expected)
            print("V8-" + key, "Kendall distance vs V5", (1 - kendalltau(data.v5, data[key]).statistic) / 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
