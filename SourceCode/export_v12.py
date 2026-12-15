"""Reproduce the fixed V12 market-expert submission locally. Does not contact Kaggle."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import dispersion_v12 as dm
import export_v10
import joint_blend as jb
import market_export as export
import numpy as np
import pandas as pd
import robust_v12
import stock_v12 as stock
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

DEST = dm.OUT / "Submission_V12_market_experts.csv"
MANIFEST = dm.OUT / "manifest.json"


def verify_decision():
    summary = pd.read_csv(dm.OUT / "gate_comparison.csv", index_col="model").loc["market"]
    if (
        not bool(summary.full_checks)
        or summary.wins < 2
        or summary.sparse_wins < 2
        or min(
            summary.delta_pooled,
            summary.delta_sparse12,
            summary.delta4,
            summary.frozen_delta,
            summary.delta_daily,
            summary.loo_lo,
            summary.val_delta_pooled,
        )
        <= 0
    ):
        raise ValueError("The historical candidate no longer meets the review criteria")
    timing = pd.read_csv(dm.OUT / "gate_permutation.csv")
    checks = timing[(timing.model == "market") & timing.period.isin(["rolling", "validation"])]
    if len(checks) != 2 or not (checks.delta > 0).all():
        raise ValueError("Missing or unfavorable stock timing diagnostic")


def infer():
    verify_decision()
    train = stock.rows(249)
    test = pd.read_parquet(
        dm.CACHE / "rows.parquet",
        columns=["sample_id", "date_enc", *stock.INPUTS],
        filters=[("date_enc", ">=", 275)],
    )
    template = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id")
    if len(test) != 57138 or not test.sample_id.is_unique or not template.index.is_unique:
        raise ValueError("Invalid test panel")
    np.testing.assert_array_equal(template.loc[test.sample_id].date_enc, test.date_enc)
    if not np.isfinite(test[stock.INPUTS]).all().all():
        raise ValueError("Missing inputs")
    config = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    cal = config["calibration"]
    if config["candidate"] != "v6c_trend" or cal["slope"] <= 0:
        raise ValueError("Invalid V8-B calibration")
    base = jb.from_csv(jb.OUT, cal).loc[test.sample_id].to_numpy()
    ids = test.date_enc.to_numpy() - 275
    model = stock.fit_stock_models(train, test, 275, include_global=False)
    up, down = (stock.unit(model[key], ids) for key in ("up", "down"))
    new = robust_v12.market_mix(base, up, down, ids)
    m0, _, sd0 = stock.center(base, ids)
    m1, _, sd1 = stock.center(new, ids)
    changed = sum(
        int(np.count_nonzero(rankdata(base[ids == k]) != rankdata(new[ids == k]))) for k in range(len(m0))
    )
    meta = dict(
        choice="market",
        reference="V8-B",
        reference_sha256=export.sha256(jb.OUT / "Submission.csv"),
        fit_first=0,
        fit_last=249,
        train_rows=len(train),
        days=len(m0),
        changed_within_day_ranks=changed,
        changed_mean_order=int(np.sum(rankdata(m0) != rankdata(m1))),
        mean_max_error=float(abs(m0 - m1).max()),
        sd_max_error=float(abs(sd0 - sd1).max()),
        model=stock.SETTINGS,
        alpha=0.5,
        probability_mapping={k: cal[k] for k in ("slope", "intercept")},
        full_panel_rank_bound=export_v10.bound(base, new),
    )
    if meta["changed_mean_order"] != 0 or max(meta["mean_max_error"], meta["sd_max_error"]) >= 1e-9:
        raise ValueError("The within-day intervention also shifted a daily mean or scale")
    return test.sample_id, expit(cal["intercept"] + cal["slope"] * new), meta


def run(release=False):
    ids, prob, record = infer()
    with TemporaryDirectory(dir=dm.OUT) as tmp:
        csv = Path(tmp) / DEST.name
        mpath = Path(tmp) / MANIFEST.name
        record["submission"] = export.write_submission(csv, ids, prob)
        dm.save_json(mpath, record)
        for src, tgt in ((csv, DEST), (mpath, MANIFEST)):
            if tgt.exists() and export.sha256(src) != export.sha256(tgt):
                raise ValueError("Refuse to replace a different archive: " + str(tgt))
            if not tgt.exists() and not release:
                raise ValueError("No archive for verification. Pass --release for the first build.")
        for src, tgt in ((csv, DEST), (mpath, MANIFEST)):
            if not tgt.exists():
                src.rename(tgt)
    print(json.dumps(record, indent=2, ensure_ascii=False))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true", help="Allow writing a new local CSV and manifest")
    with threadpool_limits(limits=2):
        run(parser.parse_args().release)
