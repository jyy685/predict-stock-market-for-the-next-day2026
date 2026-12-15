"""Read the first V11 prospective result and compare rank movements without inferring any labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

ROOT = Path("Results")
OUT = ROOT / "V11"


def read(path, ids, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"File changed {path}")
    frame = pd.read_csv(path).set_index("sample_id", verify_integrity=True)
    if len(frame) != len(ids):
        raise ValueError("Wrong size")
    values = frame.label.loc[ids]
    if not values.between(0, 1).all():
        raise ValueError("Invalid probability")
    return values


def report():
    ledger = pd.read_csv(OUT / "pre_submission_20261214.csv").set_index("version")
    second = pd.read_csv(OUT / "shadow_20261214.csv").set_index("version")
    prior = ledger.loc["size_safe"]
    actual = pd.read_csv(OUT / "reported.csv").set_index("version", verify_integrity=True).loc["size_safe"]
    assert actual.sha256 == prior.sha256 == second.at["size_safe", "sha256"]
    forecasts = {k: float(prior[k]) for k in ("projected", "experimental_shrink")}
    forecasts.update({k: float(second.at["size_safe", k]) for k in ("phase_forecast", "half_forecast")})
    for k, v in forecasts.items():
        np.testing.assert_allclose(abs(v-actual.actual), actual["error_"+k], rtol=0, atol=1e-9)
    assert int(prior.low80 <= actual.actual <= prior.high80) == actual.covered
    np.testing.assert_allclose(actual.actual-prior.known, actual.gain, rtol=0, atol=1e-9)
    days = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id").date_enc
    assert len(days) == 57138 and days.index.is_unique and days.nunique() == 18
    manifest = json.loads((ROOT / "V10/manifest.json").read_text(encoding="utf-8"))
    base = read(ROOT / "V8/blend/Submission.csv", days.index, manifest["base_sha256"])
    scores = {}
    for k, row in ledger.iterrows():
        v = "V10" if k in manifest["submissions"] else "V11"
        scores[k] = read(ROOT / v / f"Submission_{v}_{k}.csv", days.index, row.sha256)
    safe = scores["size_safe"]
    stats = {}
    for k, x in scores.items():
        change = rankdata(x)-rankdata(base)
        stats[k] = dict(same_within_day=bool(x.groupby(days).rank().equals(base.groupby(days).rank())),
                        rank_shift_correlation=float(np.corrcoef(change, rankdata(safe)-rankdata(base))[0, 1]),
                        kendall_distance_to_V8B=float((1-kendalltau(base,x).statistic)/2),
                        kendall_distance_to_size_safe=float((1-kendalltau(safe,x).statistic)/2))
    assert stats["size_safe"]["same_within_day"]
    result = dict(date="2026-12-15", source="user reported Kaggle score", version="size_safe",
                  sha256=actual.sha256, actual=float(actual.actual), benchmark=float(prior.known),
                  change=float(actual.gain), forecasts=forecasts,
                  error={k:float(actual["error_"+k]) for k in forecasts},
                  interval=[float(prior.low80), float(prior.high80)], covered=bool(actual.covered),
                  rows=len(days), dates=days.nunique(), movements=stats,
                  caveat="Full submitted rows. Correlation of rank shifts vs V8-B is not a score forecast.")
    Path("experiments/size_safe_review.json").write_text(json.dumps(
        result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(pd.DataFrame(stats).T.to_string())


if __name__ == "__main__":
    report()
