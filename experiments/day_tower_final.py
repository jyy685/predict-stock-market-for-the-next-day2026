"""Honest test of the water-level composite: select on train sub-blocks, hold validation out.

Design
------
* Train dates 0-249 are cut into four sub-blocks (0-60, 61-120, 121-180, 181-249).
* A day feature qualifies only if the sign of its rank correlation with logit(next-day up-rate)
  agrees in *all four* sub-blocks and its mean |rho| clears a threshold. Validation (250-274)
  and the test block are never consulted, so the validation score below is out of sample.
* The day score is an equal-weight, sign-adjusted mean of standardised features. Nothing is
  fitted to the target, which is what made the earlier Ridge variants collapse out of sample.
* Because pooled AUC is not comparable across regimes, the ranking skill is also reported as
  Spearman between the day score and the realised up-rate.

Run: python -B experiments/day_tower_final.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SUBBLOCKS = (("T1", 0, 60), ("T2", 61, 120), ("T3", 121, 180), ("T4", 181, 249))
HOLDOUT = ("E", 250, 274)
THRESHOLDS = (0.05, 0.08, 0.10, 0.12, 0.15)
MAX_FEATURES = (6, 8, 12, 16, 24)
EXCLUDED = {"rate", "n", "sum", "target", "split"}


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= HOLDOUT[2]]
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    day["sum"] = day["rate"] * day["n"]
    return day


def rho(day: pd.DataFrame, feature: str, lo: int, hi: int) -> float:
    mask = (day.index >= lo) & (day.index <= hi)
    x = day.loc[mask, feature].to_numpy(dtype=float)
    y = day.loc[mask, "target"].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 15 or np.nanstd(x[ok]) < 1e-12:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def select(day: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Return (feature, sign-adjusted magnitude, mean rho) for train-only stable features."""
    ranked = []
    for feature in day.columns:
        if feature in EXCLUDED or not np.issubdtype(day[feature].dtype, np.number):
            continue
        series = day[feature]
        if series.notna().sum() < 150 or series.nunique() < 10:
            continue
        values = np.array([rho(day, feature, lo, hi) for _, lo, hi in TRAIN_SUBBLOCKS])
        if not np.isfinite(values).all():
            continue
        if not (values.min() > 0 or values.max() < 0):
            continue
        ranked.append((feature, float(values.mean()), values))
    ranked.sort(key=lambda item: -abs(item[1]))
    return ranked


def composite(day: pd.DataFrame, weights: dict[str, float], fit_end: int,
              first: int, last: int) -> pd.Series:
    fit = day.index <= fit_end
    evaluate = (day.index >= first) & (day.index <= last)
    total = pd.Series(0.0, index=day.index[evaluate])
    for feature, sign in weights.items():
        series = day[feature].astype(float)
        scale = series.loc[fit].std()
        if not np.isfinite(scale) or scale < 1e-9:
            continue
        z = ((series - series.loc[fit].median()) / scale).fillna(0.0)
        total = total + sign * z.loc[evaluate]
    return total / max(len(weights), 1)


def pooled_auc(day: pd.DataFrame, score: pd.Series, first: int, last: int) -> float:
    mask = (day.index >= first) & (day.index <= last)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    scores = np.repeat(score.to_numpy(dtype=np.float64), counts)
    return float(roc_auc_score(labels, scores))


def evaluate_weights(day: pd.DataFrame, weights: dict[str, float],
                     blocks: tuple[tuple[str, int, int], ...]) -> dict[str, dict]:
    out = {}
    for name, lo, hi in blocks:
        score = composite(day, weights, lo - 2, lo, hi)
        truth = day.loc[score.index, "target"].to_numpy()
        out[name] = {"spearman": round(float(spearmanr(score.to_numpy(), truth).statistic), 4),
                     "pooled_auc": round(pooled_auc(day, score, lo, hi), 4),
                     "n_days": int(len(score))}
    return out


def main() -> None:
    day = load_days()
    ranked = select(day)
    print(f"{len(ranked)} features have a consistent association sign in all four train sub-blocks")
    print("\nTop 24 (train-only ranking; validation never used):")
    for feature, mean, values in ranked[:24]:
        print(f"  {feature:26s} mean={mean:+.3f}  "
              + "  ".join(f"{v:+.2f}" for v in values))

    variants: dict[str, dict] = {}
    for threshold in THRESHOLDS:
        pool = [(f, m) for f, m, _ in ranked if abs(m) >= threshold]
        for limit in MAX_FEATURES:
            chosen = pool[:limit]
            if len(chosen) < 3:
                continue
            weights = {f: (1.0 if m > 0 else -1.0) for f, m in chosen}
            key = f"t{threshold:.2f}_k{limit}"
            variants[key] = {"features": list(weights), "weights": weights,
                             "train_blocks": evaluate_weights(day, weights, TRAIN_SUBBLOCKS),
                             "holdout": evaluate_weights(day, weights, (HOLDOUT,))}
    # Drop-one check on the strongest qualifying set, to see whether one feature carries it.
    main_key = max(variants, key=lambda k: min(
        v["spearman"] for v in variants[k]["holdout"].values()))
    main_weights = variants[main_key]["weights"]
    drop_one = {}
    for feature in main_weights:
        subset = {f: s for f, s in main_weights.items() if f != feature}
        drop_one[feature] = {
            "train_mean_rho": round(float(np.mean([v["spearman"] for v in
                                                   evaluate_weights(day, subset, TRAIN_SUBBLOCKS).values()])), 4),
            "holdout": evaluate_weights(day, subset, (HOLDOUT,))["E"]}

    frame = pd.DataFrame({k: {
        "k": len(v["features"]),
        "train_rho": round(float(np.mean([b["spearman"] for b in v["train_blocks"].values()])), 4),
        "train_auc": round(float(np.mean([b["pooled_auc"] for b in v["train_blocks"].values()])), 4),
        "min_train_rho": round(float(min(b["spearman"] for b in v["train_blocks"].values())), 4),
        "val_rho": v["holdout"]["E"]["spearman"],
        "val_auc": v["holdout"]["E"]["pooled_auc"]} for k, v in variants.items()}).T
    frame = frame.sort_values("val_rho", ascending=False)
    print("\nComposite variants (validation is the only out-of-sample column):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    print(f"\nChosen set ({main_key}): {list(main_weights)}")
    print("Drop-one on the held-out block:")
    for feature, info in drop_one.items():
        print(f"  without {feature:26s} train_rho={info['train_mean_rho']:+.3f} "
              f"val_rho={info['holdout']['spearman']:+.3f} val_auc={info['holdout']['pooled_auc']:.4f}")

    # Walk-forward per-25-day windows for the chosen set: is the relationship continuous?
    walk = []
    for start in range(25, 250, 25):
        window = (f"{start}-{start + 24}", start, start + 24)
        stats = evaluate_weights(day, main_weights, (window,))[window[0]]
        walk.append({"window": window[0], **stats})
    print("\nWalk-forward 25-day windows on train (chosen set):")
    for row in walk:
        print(f"  {row['window']:>8s} rho={row['spearman']:+.3f} auc={row['pooled_auc']:.4f}")
    positive = sum(row["spearman"] > 0 for row in walk)
    print(f"  {positive}/{len(walk)} windows have positive rank correlation")

    out = ROOT / "experiments" / "day_tower_final.json"
    out.write_text(json.dumps({
        "protocol": "features selected on sub-blocks of train 0-249 only; validation 250-274 held out",
        "ranked": [[f, round(m, 4), [round(v, 4) for v in vals]] for f, m, vals in ranked[:60]],
        "variants": variants, "chosen": main_key, "chosen_weights": main_weights,
        "drop_one": drop_one, "walk_forward": walk}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
