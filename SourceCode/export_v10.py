"""Audit V10 ranking changes without labels and reproduce selected submission files."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau, rankdata
from threadpoolctl import threadpool_limits

import candle_range as candle
import joint_blend as jb
import market_export as export
import market_v10 as v10
import market_v5 as v5
import snapshot_features as sf
import width_bank as wb


def bound(old, new):
    """Distribution-free gain limit on the whole set for a given class proportion.

    AUC difference is the sum of positive examples' rank changes divided by
    n_positive * n_negative. The largest k shifts give an upper bound for k
    positives. No ground truth or observed leaderboard score enters this bound.
    """
    changes = np.sort(rankdata(new) - rankdata(old))[::-1]
    n = len(changes)
    k = np.arange(1, n)
    upper = changes.cumsum()[:-1] / (k * (n - k))
    return dict(bound_half=float(upper[n // 2 - 1]),
                bound_30_70=float(upper[(k >= .30 * n) & (k <= .70 * n)].max()))


def inference():
    if not (sf.CACHE / "daily.parquet").exists():
        sf.build()
    train = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:249]
    test = pd.read_parquet(sf.CACHE / "daily.parquet").loc[275:].drop(columns=v10.v6.OUTCOMES)
    raw = candle.features(["Train", "Test"])
    features = raw.drop(columns="usable").join(wb.features(["Train", "Test"]))
    changes = v10.adjustments(train.join(features), test.join(features))
    config = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    assert config["candidate"] == v10.B
    b = jb.from_csv(jb.OUT, config["calibration"])
    dates = pd.read_parquet("Test.parquet", columns=["date_enc", "sample_id"]).set_index("sample_id")
    assert dates.index.is_unique and len(dates) == len(b) == 57138
    dates = dates.loc[b.index].date_enc
    np.testing.assert_array_equal(np.sort(dates.unique()), changes.index)
    audit = dict(usable=int(raw.usable.sum()), error_count=int(raw.invalid_count.sum()),
                 days=len(raw), min_high=int(raw.high_matches.min()), min_low=int(raw.low_matches.min()))
    return changes, b, dates, audit


def outputs(record, changes, b, dates):
    original = pd.read_csv(jb.OUT / "Submission.csv").set_index("sample_id").label.loc[b.index]
    means = b.groupby(dates).mean().to_numpy()
    i, j = np.triu_indices(len(means), 1)
    audit, files = {}, {}
    for name, cal in record["calibration"].items():
        assert cal["slope"] > 0
        delta = changes[name]
        score = b + dates.map(delta)
        prob = expit(cal["intercept"] + cal["slope"] * score)
        files[name] = prob
        new = np.round(prob.to_numpy(), 12)
        after = means + delta.to_numpy()
        reversals = int(((means[i] - means[j]) * (after[i] - after[j]) < 0).sum())
        audit[name] = dict(day_flips=reversals, kendall_distance=(1 - kendalltau(original, new).statistic) / 2,
                           max_abs_change=float(delta.abs().max()), **bound(original, new))
    return files, pd.DataFrame(audit).T.rename_axis("model")


def run(choices=None):
    verify = choices is None
    path = v10.OUTPUT / "manifest.json"
    if verify:
        reference = json.loads(path.read_text(encoding="utf-8"))
        choices = reference["choices"]
    record = json.loads(v10.RECORD.read_text(encoding="utf-8"))
    changes, b, dates, geometry = inference()
    files, audit = outputs(record, changes, b, dates)
    print(audit.round(6).to_string())
    manifest = dict(choices=choices, geometry=geometry, base_sha256=export.sha256(jb.OUT / "Submission.csv"),
                    submissions={})
    with TemporaryDirectory(dir=v10.OUTPUT) as tmp:
        tmp = Path(tmp)
        audit.to_csv(tmp / "disagreement.csv", float_format="%.9f", lineterminator="\n")
        for key in choices:
            values = files[key]
            name = f"Submission_V10_{key}.csv"
            stats = export.write_submission(tmp / name, values.index, values.to_numpy())
            submitted = pd.read_csv(tmp / name)
            np.testing.assert_array_equal(values.index, submitted.sample_id)
            measure = bound(pd.read_csv(jb.OUT / "Submission.csv").label, submitted.label)
            np.testing.assert_allclose(measure["bound_30_70"], audit.loc[key, "bound_30_70"], rtol=0, atol=1e-10)
            if verify and export.sha256(v10.OUTPUT / name) != stats["sha256"]:
                raise ValueError("Reproduced file differs from archive")
            manifest["submissions"][key] = stats
        if verify:
            if reference != manifest:
                raise ValueError("Archive manifest mismatch")
            if (tmp / "disagreement.csv").read_bytes() != (v10.OUTPUT / "disagreement.csv").read_bytes():
                raise ValueError("Disagreement audit differs from archive")
        elif choices:
            for file in tmp.iterdir():
                file.replace(v10.OUTPUT / file.name)
            v5.save_json(path, manifest)
        print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", nargs="*", choices=v10.NAMES, default=None)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.release)
