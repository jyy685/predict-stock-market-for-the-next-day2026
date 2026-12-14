"""Verify local forecasts and optionally record one user-reported score. No network calls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import export_v10
import market_export as export
import score_panels as sp
from score_replay import RECORD

SECONDARY = Path("experiments/score_followup_v11.json")

MAIN = sp.OUT/"pre_submission_20261214.csv"
SHADOW = sp.OUT/"shadow_20261214.csv"
SCORES = sp.OUT/"reported.csv"
VERSIONS = sp.TEN + sp.NEW


def submission(version):
    if version not in VERSIONS:
        raise ValueError("Unknown candidate")
    tag = "V10" if version in sp.TEN else "V11"
    return Path("Results")/tag/f"Submission_{tag}_{version}.csv"


def verify():
    audit = json.loads(RECORD.read_text(encoding="utf-8"))
    extra = json.loads(SECONDARY.read_text(encoding="utf-8"))
    if export.sha256(MAIN) != audit["ledger_sha256"] or export.sha256(SHADOW) != extra["shadow_sha256"]:
        raise ValueError("Forecast ledger changed")
    if export.sha256(sp.OUT/"protocol.md") != audit["protocol_sha256"]:
        raise ValueError("Original protocol changed")
    main = pd.read_csv(MAIN).set_index("version")
    second = pd.read_csv(SHADOW).set_index("version")
    if tuple(main.index)!=VERSIONS or not main.sha256.equals(second.sha256):
        raise ValueError("Version mismatch")
    for key, row in main.iterrows():
        if export.sha256(submission(key)) != row.sha256:
            raise ValueError(f"Candidate file changed: {key}")
    return main.join(second[["phase_forecast", "half_forecast"]])


def compare(frame):
    """Inspect rank movement on the unlabeled panel without using any leaderboard value."""
    original = pd.read_csv("Results/V8/blend/Submission.csv").set_index("sample_id").label
    dates = pd.read_parquet("Test.parquet", columns=["sample_id","date_enc"]).set_index(
        "sample_id").date_enc.loc[original.index]
    v9 = pd.read_csv("Results/V9/Submission_V9_industry_joint.csv").set_index("sample_id").label.loc[original.index]
    base = rankdata(original)
    records = []
    for name in frame.index:
        csv = pd.read_csv(submission(name))
        export.tt.validate_submission(csv, export.TEMPLATE)
        s = csv.set_index("sample_id").label.loc[original.index]
        same_day = (s.groupby(dates).rank() == original.groupby(dates).rank()).all()
        corr = np.corrcoef(rankdata(s)-base, rankdata(v9)-base)[0,1]
        records.append(dict(version=name, rows=len(s), same_daily_order=bool(same_day),
                            shift_corr_v9=corr, **export_v10.bound(original, s)))
    return pd.DataFrame(records)


def record(frame, name, score, path=SCORES):
    if name not in frame.index or not 0. <= score <= 1.:
        raise ValueError("Expected one existing version and a score in [0,1]")
    r = frame.loc[name]
    values = dict(version=name, sha256=r.sha256, actual=score, gain=score-r.known,
                  covered=int(r.low80 <= score <= r.high80))
    for col in ("projected","experimental_shrink","phase_forecast","half_forecast"):
        values["error_"+col] = abs(score-r[col])
    out = pd.DataFrame([values])
    if path.exists():
        prev = pd.read_csv(path)
        if name in set(prev.version):
            raise ValueError("Score already recorded. Check the original record.")
        if list(prev.columns) != list(out.columns):
            raise ValueError("Unrecognized score ledger")
    out.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.9f", lineterminator="\n")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reported", choices=VERSIONS)
    parser.add_argument("--auc", type=float)
    args = parser.parse_args()
    if (args.reported is None) != (args.auc is None):
        parser.error("Provide both --reported and --auc or neither.")
    frozen = verify()
    if args.reported:
        print(record(frozen, args.reported, args.auc))
    else:
        print(compare(frozen).to_string(index=False))
