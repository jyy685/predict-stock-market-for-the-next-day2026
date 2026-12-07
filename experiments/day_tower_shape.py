"""Select the day-tower's shape features using only *level* columns and trend control.

Two constraints are enforced because they are what actually generalises to the test block:

* **Level only.** Test days are >=12 sessions apart, so any panel-rolling companion
  (`*_lagN`, `*_maN`, `*_zN`, `*_relN`) means something different there. Only same-day
  cross-sectional summaries are comparable across calendars.
* **Trend controlled.** Several level features drift monotonically (`ind_deg_sd` has rank
  correlation +0.85 with the calendar inside train) and validation's up-rate drifts upward by
  itself, so a raw correlation can be a shared-drift artefact. Selection therefore uses the
  partial rank correlation after regressing each side on the calendar, and rejects features
  whose own drift is large.

Reporting per block, the rolling folds (100-149, 150-199, 200-249) and the held-out validation
block (250-274) are shown side by side.

Run: python -B experiments/day_tower_shape.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BLOCKS = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249), ("E", 250, 274))
TRAIN_BLOCKS = BLOCKS[:3]
ROLLING = ((100, 149), (150, 199), (200, 249))
HOLDOUT = (250, 274)
MAX_TREND = 0.30
ROLLING_SUFFIX = re.compile(r"_(lag\d+|ma\d+|z\d+|rel\d+)$")
EXCLUDE = {"rate", "n", "sum", "target", "split"}
BREADTH = [f"breadth_prev{k}" for k in range(5)]
DECAY = 0.5


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= HOLDOUT[1]].copy()
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    return day


def residual_rank(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    ranks = rankdata(x)
    design = np.column_stack([np.ones_like(t), t.astype(float)])
    coef, *_ = np.linalg.lstsq(design, ranks, rcond=None)
    return ranks - design @ coef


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


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    reference = values.loc[fit_index].dropna().to_numpy()
    if len(reference) < 20:
        raise ValueError("fit window too short")
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = np.clip((positions - 0.5) / len(ordered), 1e-4, 1 - 1e-4)
    return pd.Series(ndtri(scaled), index=values.index)


def pooled_auc(day: pd.DataFrame, score: pd.Series, lo: int, hi: int) -> float:
    mask = (day.index >= lo) & (day.index <= hi)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    values = score.loc[day.index[mask]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite day score")
    return float(roc_auc_score(labels, np.repeat(values, counts)))


def evaluate(day: pd.DataFrame, columns: dict[str, float], weight_breadth: float,
             weight_shape: float = 1.0) -> dict[str, dict]:
    out = {}
    for name, lo, hi in BLOCKS:
        fit_index = day.index[day.index <= lo - 2]
        shape = sum(sign * rank_normal(day[col], fit_index) for col, sign in columns.items())
        shape = shape / max(len(columns), 1)
        breadth = sum(DECAY ** k * day[BREADTH[k]] for k in range(5))
        breadth = rank_normal(breadth, fit_index)
        score = weight_shape * shape + weight_breadth * breadth
        out[name] = {"pooled_auc": round(pooled_auc(day, score, lo, hi), 5),
                     "n_days": int(((day.index >= lo) & (day.index <= hi)).sum())}
    return out


def main() -> None:
    day = load_days()
    level_columns = [c for c in day.columns
                     if c not in EXCLUDE and not ROLLING_SUFFIX.search(c)
                     and np.issubdtype(day[c].dtype, np.number)
                     and day[c].notna().sum() >= 200 and day[c].nunique() >= 12]
    print(f"level columns screened: {len(level_columns)}")

    ranked = []
    all_stats = {}
    for feature in level_columns:
        stats = [block_stats(day, feature, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        if not np.isfinite(partials).all() or not np.isfinite(trends).all():
            continue
        holdout = block_stats(day, feature, *HOLDOUT)
        all_stats[feature] = {"partials": partials.tolist(), "trends": trends.tolist(),
                              "holdout_partial": None if not np.isfinite(holdout[0]) else round(holdout[0], 4)}
        if not (partials.min() > 0 or partials.max() < 0):
            continue
        if trends.max() > MAX_TREND:
            continue
        ranked.append({"feature": feature, "train_partial": float(partials.mean()),
                       "max_trend": float(trends.max()), "blocks": partials.tolist(),
                       "holdout_partial": all_stats[feature]["holdout_partial"]})
    ranked.sort(key=lambda r: -abs(r["train_partial"]))
    print(f"pass the sign/trend gate: {len(ranked)}")
    print("\nShipped dispersion features, diagnostics before the gate:")
    for feature in ("chg_iqr", "turn_iqr", "liq_sd", "chg_sd"):
        if feature in all_stats:
            info = all_stats[feature]
            print(f"  {feature:12s} partials=" + " ".join(f"{v:+.3f}" for v in info["partials"])
                  + "  trends=" + " ".join(f"{v:.2f}" for v in info["trends"])
                  + f"  | E={info['holdout_partial']}")
    print("\nTop 16 (train-only ranking, E shown for reference):")
    for entry in ranked[:16]:
        print(f"  {entry['feature']:26s} partial={entry['train_partial']:+.3f} "
              f"trend<={entry['max_trend']:.2f} "
              + " ".join(f"{v:+.2f}" for v in entry["blocks"])
              + f"  | E={entry['holdout_partial']}")

    results = {}
    for k in (2, 3, 4, 5, 6, 8, 12):
        chosen = ranked[:k]
        if len(chosen) < k:
            continue
        columns = {e["feature"]: (1.0 if e["train_partial"] > 0 else -1.0) for e in chosen}
        for weight_breadth in (0.0, 0.1, 0.25):
            key = f"k{k}_b{weight_breadth:g}"
            blocks = evaluate(day, columns, weight_breadth)
            rolling = [blocks[n]["pooled_auc"] for n, _, _ in TRAIN_BLOCKS]
            results[key] = {"k": k, "weight_breadth": weight_breadth,
                            "features": list(columns), "blocks": blocks,
                            "rolling_mean": round(float(np.mean(rolling)), 5),
                            "rolling_worst": round(float(np.min(rolling)), 5),
                            "val": blocks["E"]["pooled_auc"],
                            "min_all": round(float(min(rolling + [blocks["E"]["pooled_auc"]])), 5)}

    frame = pd.DataFrame({k: {"k": v["k"], "w_b": v["weight_breadth"],
                              "B": v["blocks"]["B"]["pooled_auc"],
                              "C": v["blocks"]["C"]["pooled_auc"],
                              "D": v["blocks"]["D"]["pooled_auc"],
                              "roll_mean": v["rolling_mean"],
                              "roll_worst": v["rolling_worst"],
                              "E": v["val"], "min_all": v["min_all"]}
                          for k, v in results.items()}).T
    frame = frame.sort_values("roll_mean", ascending=False)
    print("\nShape composites (pooled AUC per block):")
    print(frame.head(20).to_string(float_format=lambda v: f"{v:+.4f}"))

    best = frame.index[0]
    print(f"\nBest rolling mean: {best}")
    print("features:", results[best]["features"])
    print(f"rolling={results[best]['rolling_mean']} val={results[best]['val']}")

    out = ROOT / "experiments" / "day_tower_shape.json"
    out.write_text(json.dumps({"ranked": ranked, "all_stats": all_stats, "variants": results,
                               "max_trend": MAX_TREND}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
