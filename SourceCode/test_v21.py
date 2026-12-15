"""V21 replay the forecasting entry point at a historical origin and audit the CSV."""

import json
import unittest

import dispersion_v12 as dm
import export_v21 as release
import market_export as export
import numpy as np
import pandas as pd
import price_v14 as p
import stock_v12 as st
import tilt_v21 as t
from threadpoolctl import threadpool_limits


class Archive(unittest.TestCase):
    def test_archive(self):
        stats, _ = release.verify_decision()
        self.assertGreater(stats["pooled"], 0)
        meta = json.loads(release.MANIFEST.read_text(encoding="utf-8"))
        plan = pd.read_csv(release.PREDICTION).iloc[0]
        f = pd.read_csv(release.DEST)
        sample = pd.read_csv("Submission_sample.csv")
        np.testing.assert_array_equal(sample.sample_id, f.sample_id)
        self.assertTrue(f.sample_id.is_unique and len(f) == 57138 and list(f) == ["sample_id", "label"])
        self.assertTrue(f.label.between(0, 1, inclusive="neither").all())
        self.assertEqual(export.sha256(release.DEST), meta["submission"]["sha256"])
        self.assertEqual(export.sha256(release.DEST), plan.sha256)
        self.assertEqual(meta["train"], [0, 249])
        self.assertEqual(meta["inference"], [275, 292])
        self.assertEqual(meta["decision"], export.sha256(t.OUT / "decision.md"))
        self.assertEqual(meta["graph_dimensions"], 8)
        self.assertLess(max(meta["maximum_mean_error"], meta["maximum_sd_error"]), 1e-9)
        self.assertNotEqual(meta["baseline_sha256"], plan.sha256)

    def test_temporal_guards(self):
        raw = p.raw("Train")
        obs = raw[raw.date_enc == 0]
        with self.assertRaises(ValueError):
            release.features(obs.assign(label=1))
        with self.assertRaises(ValueError):
            t.build_fit(obs.assign(label=1), pd.DataFrame({"persistence": [0.0]}))
        with self.assertRaises(ValueError):
            t.apply(None, obs.assign(rate=1), None, None)

    def test_replay(self):
        # Replay scores through the final entry point, using only pre-snapshot training.
        archive = p.raw("Train")
        raw = archive[archive.date_enc <= 98].reset_index(drop=True)
        obs_raw = archive[archive.date_enc.between(100, 149)].reset_index(drop=True)
        train, persist = release.features(raw)
        obs, context = release.features(obs_raw)
        daily = dm.table(False)
        np.testing.assert_allclose(persist.persistence, daily.loc[:98, "persistence"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            context.persistence, daily.loc[100:149, "persistence"], atol=1e-10, rtol=0
        )
        data = st.rows(149)
        train["label"] = data[data.date_enc <= 98].label.to_numpy(float)
        orig = data[data.date_enc >= 100]
        np.testing.assert_array_equal(orig.sample_id, obs.sample_id)
        with np.load(t.CACHE / "100.npz") as cache:
            ref = st.reference(orig, 100)[0]
            p19, p21 = release.score(raw, train, persist, obs_raw, obs, context, 100, ref)
            np.testing.assert_allclose(p19, cache["V19"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(p21, cache["V21"], atol=1e-10, rtol=0)
            fit = t.build_fit(raw, persist)
            first = obs_raw[obs_raw.date_enc == 100]
            early = t.apply(fit, first, context.loc[[100]], p19[: len(first)])
            np.testing.assert_allclose(early, p21[: len(first)], atol=1e-10, rtol=0)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
