import unittest

import evaluate_v29 as check
import hurdle_v29 as h
import numpy as np
import pandas as pd
from scipy.special import expit


class HurdleTest(unittest.TestCase):
    def test_end_to_end_evaluation(self):
        rng = np.random.default_rng(125)
        days = np.repeat(np.arange(50), 8)
        y = np.tile(np.arange(8) % 2, 50)
        y = y.astype(int)
        base = rng.normal(size=len(y))
        scores = {"V21": base, "hurdle": base + y, "binary": base - 0.1 * y}
        rows, draws, _ = check.evaluate(y, days, "100", scores)
        for val in (False, True):
            groups = check.ev.TRAIN_PERIODS + (check.ev.VALID_PERIODS if val else [])
            frame = pd.DataFrame([dict(r, period=k) for k in groups for r in rows])
            a = check.summarize(frame, [draws] * 3, val).set_index("model")
            self.assertTrue(a.loc["hurdle", "train_pass"])
            self.assertFalse(a.loc["binary", "train_pass"])
            self.assertAlmostEqual(a.loc["V21", "rolling"], 0.0)
            self.assertIn("other", a.columns)
            self.assertEqual("validation" in a.columns, val)

    def test_two_stage_identity(self):
        x = np.linspace(-10, 10, 65)
        p = np.linspace(0, 0.99, 65)
        np.testing.assert_allclose(expit(h.hurdle(x, p)), (1 - p) * expit(x), atol=1e-14)
        np.testing.assert_equal(h.hurdle(x, np.zeros_like(p)), x)
        with self.assertRaises(ValueError):
            h.hurdle(x, p + 0.5)

    def test_label_alignment_and_time_guard(self):
        n = 30
        z = np.tile(np.arange(n), 4)
        d = np.repeat(np.arange(4), n)
        current = (z + d) % 3
        table = pd.DataFrame(
            dict(
                Stk_enc=z,
                date_enc=d,
                label=((z + d + 1) % 3 == 2).astype(int),
                v_missing=0,
                v_ret=(current - 1) * 0.02,
                up_lag0=(current == 2).astype(int),
            )
        )
        train, counts = h.targets(table, 5)
        self.assertEqual(counts["flat"], 30)
        self.assertEqual(counts["last_x"], 2)
        self.assertEqual(train.shape[0], 90)
        self.assertFalse(train.filter(regex="next_|absent").shape[1])
        np.testing.assert_equal(
            train.flat.to_numpy(), ((train.date_enc + train.Stk_enc) % 3 == 0).to_numpy()
        )
        table.loc[60, "up_lag0"] = 1 - table.loc[60, "up_lag0"]
        second, counts = h.targets(table, 5)
        self.assertEqual(len(second), 89)
        self.assertEqual(counts["aligned"], 89)
        with self.assertRaises(ValueError):
            h.targets(table, 4)
        with self.assertRaises(ValueError):
            h.targets(table.assign(date_enc=d + 247), 275)

    def test_permutation_strata(self):
        obs = pd.DataFrame(dict(date_enc=np.repeat([4, 5], 100), v_size=np.tile(np.arange(100), 2)))
        p = np.arange(200)
        t = h.permutation(p, obs)
        np.testing.assert_array_equal(np.sort(t), p)
        np.testing.assert_array_equal(t // 100, p // 100)
        b = np.minimum((5 * obs.groupby("date_enc").v_size.rank(pct=True).to_numpy()).astype(int), 4)
        np.testing.assert_array_equal(b[t], b)
        self.assertGreater(int(np.sum(t != p)), 100)

    def test_inference_and_scale(self):
        class Fake:
            def predict_proba(self, x, raw_score=False):
                if raw_score:
                    return x.v_ret.to_numpy()
                p = expit(x.v_turn.to_numpy())
                return np.column_stack([1 - p, p])

        models = {("move", False): Fake(), ("move", True): Fake(), "flat": Fake()}
        r = np.random.default_rng(110)
        x = pd.DataFrame(r.normal(size=(40, len(h.INPUTS))), columns=h.INPUTS)
        x = x.assign(
            sample_id=np.arange(40),
            date_enc=np.repeat([275, 276], 20),
            Stk_enc=np.tile(np.arange(20), 2),
            up_lag0=0,
        )
        y = r.normal(size=40)
        s, _ = h.apply(models, x, y, 275, False)
        for f in [np.average, np.std]:
            np.testing.assert_allclose(f(y.reshape(2, 20), axis=1), f(s["hurdle"].reshape(2, 20), axis=1))
        for forbidden in ("label", "flat", "next_move"):
            with self.assertRaises(ValueError):
                h.apply(models, x.assign(**{forbidden: 0}), y, 275, False)
        s2, _ = h.apply(models, x.iloc[:20], y[:20], 275, False)
        np.testing.assert_allclose(s["hurdle"][:20], s2["hurdle"])


if __name__ == "__main__":
    unittest.main()
