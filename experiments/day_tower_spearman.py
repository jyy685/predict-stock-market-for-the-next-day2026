"""Evaluate day-tower features with a scale-free diagnostic.

Pooled AUC is not comparable across time blocks because the spread of the target (each day's
up-rate) differs by regime: validation rates span 2.7%-94.3%, so almost any day-ordering
score looks strong there. Spearman rank correlation between the day score and the realised
up-rate is invariant to that spread, so it is used for selection and for judging whether a
signal is persistent or episodic.

Run: python -B experiments/day_tower_spearman.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TRAIN_BLOCKS = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249))
VAL_BLOCK = ("E", 250, 274)
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
SELECTIONS = ((0.10, 6), (0.10, 12), (0.06, 8), (0.06, 16), (0.04, 24))


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= VAL_BLOCK[2]]
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    day["sum"] = day["rate"] * day["n"]
    return day


def block_corr(day: pd.DataFrame, feature: str) -> dict[str, float]:
    out = {}
    for name, lo, hi in (*TRAIN_BLOCKS, VAL_BLOCK):
        mask = (day.index >= lo) & (day.index <= hi)
        x = day.loc[mask, feature].to_numpy(dtype=float)
        y = day.loc[mask, "target"].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        out[name] = float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 20 else np.nan
    return out


def rank_features(day: pd.DataFrame) -> list[tuple[str, float, dict[str, float]]]:
    excluded = {"rate", "n", "sum", "target", "split"}
    ranked = []
    for feature in day.columns:
        if feature in excluded or not np.issubdtype(day[feature].dtype, np.number):
            continue
        series = day[feature]
        if series.notna().sum() < 150 or series.nunique() < 10:
            continue
        corrs = block_corr(day, feature)
        if not all(np.isfinite(corrs[name]) for name, _, _ in TRAIN_BLOCKS):
            continue
        train_values = np.array([corrs[name] for name, _, _ in TRAIN_BLOCKS])
        if not (train_values.min() > 0 or train_values.max() < 0):
            continue
        ranked.append((feature, float(train_values.mean()), corrs))
    ranked.sort(key=lambda item: -abs(item[1]))
    return ranked


def fit_and_score(day: pd.DataFrame, columns: list[str], first: int, last: int,
                  alpha: float) -> pd.Series:
    fit = day.index <= first - 2
    evaluate = (day.index >= first) & (day.index <= last)
    target = logit((day.loc[fit, "sum"] + 0.5) / (day.loc[fit, "n"] + 1.0))
    frame = day[columns].replace([np.inf, -np.inf], np.nan)
    frame = frame.fillna(frame.loc[fit].median())
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(frame.loc[fit], target)
    return pd.Series(model.predict(frame.loc[evaluate]), index=frame.loc[evaluate].index)


def pooled_auc(day: pd.DataFrame, score: pd.Series, first: int, last: int) -> float:
    """Row-level AUC of a score broadcast over each day's rows."""
    mask = (day.index >= first) & (day.index <= last)
    scores = score.to_numpy(dtype=np.float64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    scores = np.repeat(scores, counts)
    return float(roc_auc_score(labels, scores))


def main() -> None:
    day = load_days()
    print(f"days={len(day)} train=0..249 val=250..274 columns={day.shape[1]}")
    ranked = rank_features(day)
    print(f"{len(ranked)} features pass the train-block sign-consistency filter")
    print("\nTop 20 by |mean train Spearman| (E is the held-out block):")
    for name, mean, corrs in ranked[:20]:
        print(f"  {name:26s} mean={mean:+.3f} "
              f"B={corrs['B']:+.3f} C={corrs['C']:+.3f} D={corrs['D']:+.3f} E={corrs['E']:+.3f}")

    records = {}
    for threshold, top_k in SELECTIONS:
        pool = [name for name, mean, _ in ranked if abs(mean) >= threshold]
        columns = pool[:top_k]
        if len(columns) < 2:
            continue
        for alpha in ALPHAS:
            key = f"t{threshold:.2f}_k{top_k}_a{alpha:g}"
            entry = {"features": columns, "alpha": alpha, "blocks": {}}
            for name, lo, hi in (*TRAIN_BLOCKS, VAL_BLOCK):
                score = fit_and_score(day, columns, lo, hi, alpha)
                truth = day.loc[score.index, "target"].to_numpy()
                entry["blocks"][name] = {
                    "spearman": round(float(spearmanr(score.to_numpy(), truth).statistic), 4),
                    "pooled_auc": round(pooled_auc(day, score, lo, hi), 4)}
            spearman = [entry["blocks"][n]["spearman"] for n, _, _ in TRAIN_BLOCKS]
            entry["rolling_spearman_mean"] = round(float(np.mean(spearman)), 4)
            entry["val_spearman"] = entry["blocks"]["E"]["spearman"]
            entry["all_positive"] = bool(min(spearman + [entry["val_spearman"]]) > 0)
            records[key] = entry

    frame = pd.DataFrame({k: {"roll_rho": v["rolling_spearman_mean"],
                              "val_rho": v["val_spearman"],
                              "B": v["blocks"]["B"]["spearman"],
                              "C": v["blocks"]["C"]["spearman"],
                              "D": v["blocks"]["D"]["spearman"],
                              "E": v["blocks"]["E"]["spearman"],
                              "roll_auc": round(np.mean([v["blocks"][n]["pooled_auc"] for n, _, _ in TRAIN_BLOCKS]), 4),
                              "val_auc": v["blocks"]["E"]["pooled_auc"],
                              "k": len(v["features"]),
                              "alpha": v["alpha"]} for k, v in records.items()}).T
    frame = frame.sort_values("roll_rho", ascending=False)
    print("\nRidge on deviation features (Spearman is comparable across blocks):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    best = frame.index[0]
    print(f"\nSelected: {best} (k={len(records[best]['features'])}, alpha={records[best]['alpha']})")
    print("features:", records[best]["features"])

    out = ROOT / "experiments" / "day_tower_spearman.json"
    out.write_text(json.dumps({"protocol": "features selected on train blocks 100-249 only; "
                                           "validation block 250-274 held out",
                               "ranked": [[n, round(m, 4), {k: round(v, 4) for k, v in c.items()}]
                                          for n, m, c in ranked[:80]],
                               "variants": records}, indent=1), encoding="utf-8")
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
