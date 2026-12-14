"""Check feature timing, all reference rankings and the V9 export on the local panel."""
import json
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import industry_v9 as v9
import industry_close as ic
import joint_blend as jb
import market_export as export
import snapshot_features as sf
import two_tower as tt


class TestIndustry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(v9.RECORD.read_text(encoding="utf-8"))
        cls.day = pd.read_parquet(sf.CACHE / "daily.parquet").join(pd.read_csv(ic.CACHE, index_col="date_enc"))
        cls.tag = "industry_joint"

    def test_timing(self):
        train = self.day.loc[:249]
        with self.assertRaises(ValueError):
            v9.adjustments(train, self.day.loc[275:])
        with self.assertRaises(ValueError):
            v9.adjustments(train, self.day.loc[250:].drop(columns=v9.v8.OUTCOMES))
        future = self.day.loc[275:].drop(columns=v9.v8.OUTCOMES)
        together = v9.adjustments(train, future)
        for d in future.index:
            solo = v9.adjustments(train, future.loc[[d]])
            np.testing.assert_allclose(together.loc[d], solo.loc[d], atol=1e-12, rtol=0)

    def test_archive_and_stress(self):
        before = json.loads(jb.RECORD.read_text(encoding="utf-8"))
        for key, fields in before["summary"].items():
            for field, value in fields.items():
                self.assertAlmostEqual(self.record["summary"][key][field], value, places=10)
        for row in before["stress"]["records"]:
            self.assertAlmostEqual(self.record["paired_18"][row["model"]]["mean"], row["mean"], places=10)
        self.assertAlmostEqual(self.record["target_gap"], .0066)
        self.assertEqual(self.record["decision"]["eligible"], [])
        self.assertEqual([key for key, ok in self.record["decision"]["checks"][self.tag].items()
                          if not ok], ["sparse"])

    def test_exact_export_and_ranking(self):
        file = v9.OUT / "Submission_V9_industry_joint.csv"
        manifest = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(export.sha256(file), manifest["submission"]["sha256"])
        frame = pd.read_csv(file)
        tt.validate_submission(frame, export.TEMPLATE)
        base = json.loads(jb.RECORD.read_text(encoding="utf-8"))
        original = jb.from_csv(jb.OUT, base["calibration"])
        np.testing.assert_array_equal(frame.sample_id, original.index)
        dates = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id")
        dates = dates.loc[original.index].date_enc
        delta = v9.adjustments(self.day.loc[:249], self.day.loc[275:].drop(columns=v9.v8.OUTCOMES))
        score = original + dates.map(delta[self.tag])
        cal = self.record["calibration"][self.tag]
        self.assertGreater(cal["slope"], 0.)
        expected = expit(cal["intercept"] + cal["slope"] * score)
        np.testing.assert_allclose(frame.label, expected, atol=5.1e-13, rtol=0)
        self.assertLess((score - original).groupby(dates).std().max(), 1e-12)
        a, b = [s.groupby(dates).mean().to_numpy() for s in (score, original)]
        i, j = np.triu_indices(18, 1)
        self.assertEqual(int(((a[i] - a[j]) * (b[i] - b[j]) < 0).sum()), 3)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main(verbosity=2)
