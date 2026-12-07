"""Diagnose where next-day predictability lives: day-level water level vs within-day ranking.

Read-only exploration. Reports daily up-rate persistence, overlap rate of consecutive
days' constituents, and the theoretical pooled-AUC ceiling of a perfect day-level model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
COLS = ["date_enc", "Stk_enc", "label", "feature001", "feature002", "feature003",
        "feature011", "feature012", "feature013", "feature014",
        "up_lag0", "up_lag1", "up_lag2", "up_lag3", "up_lag4"]


def load(split: str) -> pd.DataFrame:
    cols = [c for c in COLS if c != "label"] + ([] if split == "Test" else ["label"])
    return pq.read_table(ROOT / f"{split}.parquet", columns=cols).to_pandas()


def daily(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby("date_enc", sort=True)
    out = pd.DataFrame({"n": g.size(), "rate": g["label"].mean()})
    chg = g["feature013"]
    out["chg_mean"] = chg.mean()
    out["chg_med"] = chg.median()
    out["chg_sd"] = chg.std()
    out["chg_iqr"] = chg.quantile(0.75) - chg.quantile(0.25)
    out["chg_skew"] = chg.skew()
    out["chg_q10"] = chg.quantile(0.10)
    out["chg_q90"] = chg.quantile(0.90)
    out["turn_mean"] = g["feature011"].mean()
    out["turn_sd"] = g["feature011"].std()
    out["liq_mean"] = g["feature014"].mean()
    out["up0_rate"] = g["up_lag0"].apply(lambda s: (s > 0).mean())
    out["up1_rate"] = g["up_lag1"].apply(lambda s: (s > 0).mean())
    out["up2_rate"] = g["up_lag2"].apply(lambda s: (s > 0).mean())
    out["up3_rate"] = g["up_lag3"].apply(lambda s: (s > 0).mean())
    out["up4_rate"] = g["up_lag4"].apply(lambda s: (s > 0).mean())
    out["lag_missing"] = g["up_lag0"].apply(lambda s: (s < 0).mean())
    return out


def main() -> None:
    train = load("Train")
    val = load("Validation")
    test = load("Test")

    train_daily = daily(train)
    val_daily = daily(val)
    train_daily["split"] = "train"
    val_daily["split"] = "val"
    both = pd.concat([train_daily, val_daily])

    print("Train daily rate: min=%.3f med=%.3f max=%.3f sd=%.3f" % (
        train_daily["rate"].min(), train_daily["rate"].median(),
        train_daily["rate"].max(), train_daily["rate"].std()))
    print("Val   daily rate: min=%.3f med=%.3f max=%.3f sd=%.3f" % (
        val_daily["rate"].min(), val_daily["rate"].median(),
        val_daily["rate"].max(), val_daily["rate"].std()))
    print("Train rows/day: min=%d max=%d" % (train_daily["n"].min(), train_daily["n"].max()))
    print("Val   rows/day: min=%d max=%d" % (val_daily["n"].min(), val_daily["n"].max()))
    print("Test rows/day: min=%d max=%d" % (
        test.groupby("date_enc").size().min(), test.groupby("date_enc").size().max()))

    # Persistence of the day-level water level.
    for name, frame in (("train", train_daily), ("val", val_daily)):
        r = frame["rate"].to_numpy()
        print(f"{name}: rate lag1 corr={np.corrcoef(r[:-1], r[1:])[0,1]:.4f} "
              f"lag2={np.corrcoef(r[:-2], r[2:])[0,1]:.4f} lag5={np.corrcoef(r[:-5], r[5:])[0,1]:.4f}")

    # Candidate same-day predictors of tomorrow's aggregate rate.
    predictors = [c for c in train_daily.columns if c not in ("rate", "split")]
    corr = {}
    for col in predictors:
        x = train_daily[col].to_numpy(dtype=float)
        target = train_daily["rate"].shift(-1).to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(target)
        corr[col] = float(np.corrcoef(x[ok], target[ok])[0, 1])
    ordered = sorted(corr.items(), key=lambda kv: -abs(kv[1]))
    print("\nTop |corr| with next-day up rate (train, day level):")
    for col, value in ordered[:15]:
        print(f"  {col:12s} {value:+.4f}")

    # Constituent overlap between consecutive days, and between train/val/test boundaries.
    by_day = {int(d): set(g["Stk_enc"]) for d, g in train.groupby("date_enc")}
    overlap = [len(by_day[d] & by_day[d - 1]) / len(by_day[d]) for d in sorted(by_day)[1:]]
    print(f"\nConsecutive-day constituent overlap (train): mean={np.mean(overlap):.4f} "
          f"min={np.min(overlap):.4f} max={np.max(overlap):.4f}")
    print(f"Val stocks seen in train: {test['Stk_enc'].isin(train['Stk_enc']).mean():.4f} "
          f"(validated similarly for {val['Stk_enc'].isin(train['Stk_enc']).mean():.4f})")

    # Theoretical pooled-AUC ceiling from a perfect day-level model: 1.0 by construction.
    # Report instead how much of the pooled AUC the day-level component can carry:
    # pooled AUC of the true day rate (oracle water level) on validation.
    from sklearn.metrics import roc_auc_score
    oracle = val["date_enc"].map(val_daily["rate"])
    print(f"\nValidation pooled AUC of oracle day rate: {roc_auc_score(val['label'], oracle):.6f}")
    print(f"Validation pooled AUC of constant rate:    {roc_auc_score(val['label'], np.full(len(val), 0.47)):.6f}")

    payload = {
        "train_daily": train_daily.drop(columns="split").round(6).to_dict(orient="list"),
        "val_daily": val_daily.drop(columns="split").round(6).to_dict(orient="list"),
        "consecutive_overlap_mean": float(np.mean(overlap)),
        "next_day_rate_corr": {k: round(v, 6) for k, v in corr.items()},
    }
    out = ROOT / "experiments" / "recon_daily.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    both.drop(columns="split").to_csv(ROOT / "experiments" / "recon_daily.csv", index=False)
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
