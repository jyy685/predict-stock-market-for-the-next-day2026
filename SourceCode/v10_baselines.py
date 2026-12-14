"""Reproduce scored baselines on identical held-out rows. No leaderboard-fitted coefficients."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import industry_close as ic
import industry_v9 as v9
import joint_v8 as v8
import market_evaluation as ev
import market_v5 as v5
import regime_v6 as v6
import snapshot_features as sf

CACHE = Path("outputs/v10")
OUTPUT = Path("Results/V10")
B = v9.LIVE
ORIGINS = {**v6.FOLD_END, 50: 274}
HISTORY = [
    ("V3", "V5", "v3", .62866), ("V4", "V5", "v4", .63498),
    ("V5 stable", "V5", "guard_only", .63761), ("V5 aggressive", "V5", "guard_combined", .64117),
    ("V7-A", "V6", "V7-A", .61487), ("V8-B", "V9", B, .64340),
    ("V8-A", "V9", v9.A, .62053), ("V9", "V9", "industry_joint", .63911)]
METRICS = ["rolling", "sparse", "worst_sparse", "frozen", "multi_gap", "val_pooled",
           "daily", "val_daily", "large_gap_loss", "val_large_loss"]


def retrospective():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for version, folder, key, score in HISTORY:
        source = pd.read_csv(Path("Results") / folder / "metrics.csv", index_col=0)
        records.append(dict(version=version, reported=score, **source.loc[key, METRICS].to_dict()))
    table = pd.DataFrame(records).set_index("version")
    table.to_csv(OUTPUT / "scored_models.csv", float_format="%.9f", lineterminator="\n")
    # Leave each submitted model out once. Related models share a training history.
    loo = pd.DataFrame({name: table.drop(name).corr(method="spearman").reported for name in table.index})
    compare = pd.DataFrame(dict(spearman=table.corr(method="spearman").reported,
                                min_leave_one_out=loo.min(axis=1), max_leave_one_out=loo.max(axis=1)))
    compare.loc[METRICS].to_csv(OUTPUT / "rank_check.csv", float_format="%.9f", lineterminator="\n")


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not all((sf.CACHE / name).exists() for name in ("rows.parquet", "daily.parquet")):
        sf.build()
    if not all((v9.gp.OUT / f"rows{k}.parquet").exists() for k in v6.FOLD_END):
        v9.gp.cache_rows()
    if not ic.CACHE.exists():
        ic.build()
    day, rows, local = v8.load()
    full = day.join(pd.read_csv(ic.CACHE, index_col="date_enc"))
    archive = json.loads(v9.RECORD.read_text(encoding="utf-8"))
    for origin, end in ORIGINS.items():
        print("Reconstructing", origin, end, flush=True)
        block, scores = v9.forecast(full, rows, local, origin, end)
        frame = block[["date_enc", "sample_id", "label"]].copy()
        for name in ("guard_only", "guard_combined", B, "industry_joint"):
            frame[name] = scores[name]
        if origin == 50:
            check = v9.schedule_scores(block, {B: scores[B]})
            np.testing.assert_allclose(check[B].mean(), archive["paired_18"][B]["mean"], rtol=0, atol=1e-10)
        for key, start, stop in v5.FOLDS:
            if origin != (100 if key == "frozen" else start):
                continue
            select = frame[frame.date_enc.between(start, stop)]
            for name in [B, "industry_joint"]:
                check = ev.block_metrics(select.label.to_numpy(), select.date_enc.to_numpy(), select[name].to_numpy())[0]
                for field in ("pooled", "daily", "sparse12"):
                    np.testing.assert_allclose(check[field], archive["folds"][key][name][field], rtol=0, atol=1e-10)
        frame.to_parquet(CACHE / f"baseline_{origin}.parquet", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        retrospective()
        build()
