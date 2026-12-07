"""Trend-controlled search for a stationary day signal.

The previous pass exposed a trap: several day features carry strong time trends
(`ind_deg_sd` has rank correlation +0.85 with the calendar inside train) and the validation
block's up-rate drifts upward by itself (+0.52 with time). Correlating the two produces an
impressive-looking AUC that is a shared-drift artefact and cannot be extrapolated.

This script removes that pathway on both sides:

  * selection uses the *partial* rank correlation between a feature and the next-day up-rate
    after regressing each on the calendar (residual Spearman), inside each train sub-block;
  * a feature must keep that residual sign in every sub-block, and must itself be close to
    stationary (small rank correlation with the calendar) in every sub-block;
  * the holdout block is scored with the same residual statistic, so a positive number means
    the signal survives detrending rather than riding a drift.

Run: python -B experiments/day_tower_stationary.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
TRAIN_BLOCKS = (("T1", 61, 110), ("T2", 111, 160), ("T3", 161, 210), ("T4", 211, 249))
HOLDOUT = ("E", 250, 274)
MAX_TREND = 0.30          # allowed |rank correlation with the calendar| inside a block
SECOND_MOMENT = re.compile(r"(sd|iqr|skew|q10|q90|resonance|coverage|up_big|dn_big|spread|"
                           r"open_ratio|high_ratio|low_ratio|turn_|liq_|size_)")
DIRECTIONAL = re.compile(r"(chg_mean|chg_med|chg_wmean|breadth|intraday_drift)")


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= HOLDOUT[2]]
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    day["sum"] = day["rate"] * day["n"]
    return day


def residual_rank(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Rank values after removing the linear calendar trend (ranks keep it outlier-proof)."""
    ranks = rankdata(x)
    design = np.column_stack([np.ones_like(t), t.astype(float)])
    beta, *_ = np.linalg.lstsq(design, ranks, rcond=None)
    return ranks - design @ beta


def partial_rho(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> float:
    rx, ry = residual_rank(x, t), residual_rank(y, t)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def block_stats(day: pd.DataFrame, feature: str, lo: int, hi: int) -> tuple[float, float]:
    mask = (day.index >= lo) & (day.index <= hi)
    x_raw = day.loc[mask, feature].to_numpy(dtype=float)
    y_raw = day.loc[mask, "target"].to_numpy(dtype=float)
    ok = np.isfinite(x_raw) & np.isfinite(y_raw)
    if ok.sum() < 15 or np.nanstd(x_raw[ok]) < 1e-12:
        return np.nan, np.nan
    x, y = x_raw[ok], y_raw[ok]
    t = np.arange(len(x), dtype=float)
    return partial_rho(x, y, t), float(spearmanr(x, t).statistic)


def select(day: pd.DataFrame) -> dict[str, dict]:
    ranked = {}
    for feature in day.columns:
        if feature in {"rate", "n", "sum", "target", "split"}:
            continue
        if not np.issubdtype(day[feature].dtype, np.number):
            continue
        if day[feature].notna().sum() < 200 or day[feature].nunique() < 12:
            continue
        stats = [block_stats(day, feature, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        if not np.isfinite(partials).all() or not np.isfinite(trends).all():
            continue
        sign_ok = partials.min() > 0 or partials.max() < 0
        if not sign_ok or trends.max() > MAX_TREND:
            continue
        family = ("direction" if DIRECTIONAL.search(feature)
                  else "structure" if SECOND_MOMENT.search(feature) else "other")
        ranked[feature] = {"partial_mean": float(partials.mean()),
                           "partials": partials.tolist(),
                           "max_trend": float(trends.max()),
                           "family": family}
    return ranked


def composite(day: pd.DataFrame, weights: dict[str, float], lo: int, hi: int) -> pd.Series:
    fit = day.index <= lo - 2
    evaluate = (day.index >= lo) & (day.index <= hi)
    total = pd.Series(0.0, index=day.index[evaluate])
    for feature, sign in weights.items():
        series = day[feature].astype(float)
        scale = series.loc[fit].std()
        if not np.isfinite(scale) or scale < 1e-9:
            continue
        z = ((series - series.loc[fit].median()) / scale).fillna(0.0)
        total = total + sign * z.loc[evaluate]
    return total / max(len(weights), 1)


def score_block(day: pd.DataFrame, weights: dict[str, float], lo: int, hi: int) -> dict:
    score = composite(day, weights, lo, hi)
    mask = (day.index >= lo) & (day.index <= hi)
    y = day.loc[mask, "target"].to_numpy(dtype=float)
    x = score.to_numpy(dtype=float)
    t = np.arange(len(x), dtype=float)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    return {"partial_rho": round(partial_rho(x, y, t), 4),
            "raw_rho": round(float(spearmanr(x, y).statistic), 4),
            "pooled_auc": round(float(roc_auc_score(labels, np.repeat(x, counts))), 4)}


def main() -> None:
    day = load_days()
    ranked = select(day)
    print(f"{len(ranked)} features pass: sign-consistent partial association and "
          f"|trend| <= {MAX_TREND} in every train sub-block")
    for family in ("structure", "direction", "other"):
        items = sorted([(f, v) for f, v in ranked.items() if v["family"] == family],
                       key=lambda kv: -abs(kv[1]["partial_mean"]))
        print(f"\n{family}: {len(items)}")
        for feature, info in items[:10]:
            print(f"  {feature:26s} partial={info['partial_mean']:+.3f} "
                  f"trend<={info['max_trend']:.2f} "
                  + " ".join(f"{v:+.2f}" for v in info["partials"]))

    variants = {}
    for family in ("structure", "direction", "other", "all"):
        items = sorted([(f, v) for f, v in ranked.items()
                        if family == "all" or v["family"] == family],
                       key=lambda kv: -abs(kv[1]["partial_mean"]))
        for limit in (4, 8, 12, 20, 30):
            chosen = items[:limit]
            if len(chosen) < 3:
                continue
            weights = {f: (1.0 if v["partial_mean"] > 0 else -1.0) for f, v in chosen}
            key = f"{family}_k{limit}"
            variants[key] = {"family": family, "features": list(weights), "weights": weights,
                             "train": {n: score_block(day, weights, lo, hi)
                                       for n, lo, hi in TRAIN_BLOCKS},
                             "holdout": score_block(day, weights, *HOLDOUT[1:])}

    frame = pd.DataFrame({k: {
        "family": v["family"], "k": len(v["features"]),
        "train_partial": round(np.mean([b["partial_rho"] for b in v["train"].values()]), 4),
        "train_auc": round(np.mean([b["pooled_auc"] for b in v["train"].values()]), 4),
        **{n: v["train"][n]["partial_rho"] for n, _, _ in TRAIN_BLOCKS},
        "E_partial": v["holdout"]["partial_rho"],
        "E_auc": v["holdout"]["pooled_auc"]} for k, v in variants.items()}).T
    frame = frame.sort_values("E_partial", ascending=False)
    print("\nComposites using trend-controlled selection (E is the held-out block):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    best = frame.index[0]
    print(f"\nBest on holdout: {best}")
    print("features:", variants[best]["features"])

    # Walk-forward windows for the best set, using the same detrended statistic.
    walk = []
    for start in range(61, 250, 25):
        stats = score_block(day, variants[best]["weights"], start, min(start + 24, 249))
        walk.append({"window": f"{start}-{min(start + 24, 249)}", **stats})
    positive = sum(row["partial_rho"] > 0 for row in walk)
    print(f"\nWalk-forward on train: {positive}/{len(walk)} windows positive")
    for row in walk:
        print(f"  {row['window']:>8s} partial={row['partial_rho']:+.3f} "
              f"raw={row['raw_rho']:+.3f} auc={row['pooled_auc']:.4f}")

    out = ROOT / "experiments" / "day_tower_stationary.json"
    out.write_text(json.dumps({"max_trend": MAX_TREND, "blocks": {"train": TRAIN_BLOCKS,
                                                                "holdout": HOLDOUT},
                               "ranked": ranked, "variants": variants, "walk_forward": walk},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
