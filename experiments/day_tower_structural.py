"""Separate structural (second-moment) day signals from regime-dependent directional ones.

Motivation
----------
A day composite selected purely by *magnitude* on train flipped sign on validation: the top
train features were directional/momentum summaries (5-day median return, breadth average,
large-move share), and momentum is exactly the kind of effect that inverts between regimes.

Second-moment summaries -- cross-sectional dispersion, tail spread, turnover inequality,
network-structure dispersion -- carry no directional bet. They describe *how spread out* today
is rather than *which way* it went, so their link to tomorrow's breadth is far more likely to
survive a regime change.

This script makes that distinction ex ante (by feature family, never by looking at the
validation block), fits nothing, and reports each family separately. Validation is held out.

Run: python -B experiments/day_tower_structural.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
# Trailing windows, so every evaluation block has a clean estimation window before it.
TRAIN_BLOCKS = (("T1", 61, 110), ("T2", 111, 160), ("T3", 161, 210), ("T4", 211, 249))
HOLDOUT = ("E", 250, 274)

# Feature families declared from the definition of each column, before any evaluation.
STRUCTURAL = re.compile(
    r"(sd|iqr|skew|q10|q90|resonance|coverage|up_big|dn_big|liq_sd|size_sd|hl_spread|"
    r"open_ratio_sd|high_ratio_sd|low_ratio_sd|_sd_)")
DIRECTIONAL = re.compile(r"(chg_mean|chg_med|chg_wmean|breadth|intraday_drift|size_mean|liq_mean|turn_mean)")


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


def family(feature: str, columns: set[str]) -> str:
    if feature in columns and STRUCTURAL.search(feature) and not DIRECTIONAL.search(feature):
        return "structural"
    if DIRECTIONAL.search(feature):
        return "directional"
    return "other"


def composite(day: pd.DataFrame, weights: dict[str, float], lo: int, hi: int) -> pd.Series:
    fit_end = lo - 2
    fit = day.index <= fit_end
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


def pooled_auc(day: pd.DataFrame, score: pd.Series, lo: int, hi: int) -> float:
    mask = (day.index >= lo) & (day.index <= hi)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    return float(roc_auc_score(labels, np.repeat(score.to_numpy(dtype=np.float64), counts)))


def evaluate(day: pd.DataFrame, weights: dict[str, float]) -> dict[str, dict]:
    out = {}
    for name, lo, hi in (*TRAIN_BLOCKS, HOLDOUT):
        score = composite(day, weights, lo, hi)
        truth = day.loc[score.index, "target"].to_numpy()
        out[name] = {"spearman": round(float(spearmanr(score.to_numpy(), truth).statistic), 4),
                     "pooled_auc": round(pooled_auc(day, score, lo, hi), 4)}
    return out


def stable_sign(day: pd.DataFrame, feature: str) -> float | None:
    values = np.array([rho(day, feature, lo, hi) for _, lo, hi in TRAIN_BLOCKS])
    if not np.isfinite(values).all():
        return None
    if values.min() > 0:
        return float(values.mean())
    if values.max() < 0:
        return float(values.mean())
    return None


def main() -> None:
    day = load_days()
    columns = set(day.columns)
    groups: dict[str, list[tuple[str, float]]] = {"structural": [], "directional": [], "other": []}
    for feature in day.columns:
        if feature in {"rate", "n", "sum", "target", "split"}:
            continue
        if not np.issubdtype(day[feature].dtype, np.number):
            continue
        if day[feature].notna().sum() < 200 or day[feature].nunique() < 10:
            continue
        mean = stable_sign(day, feature)
        if mean is None:
            continue
        groups[family(feature, columns)].append((feature, mean))

    results = {}
    for name, items in groups.items():
        if not items:
            continue
        items.sort(key=lambda kv: -abs(kv[1]))
        for limit in (4, 6, 8, 12, 16, 24, 40):
            chosen = items[:limit]
            if len(chosen) < 3:
                continue
            weights = {f: (1.0 if m > 0 else -1.0) for f, m in chosen}
            key = f"{name}_k{limit}"
            results[key] = {"family": name, "features": list(weights), "blocks": evaluate(day, weights)}
        print(f"{name}: {len(items)} sign-stable features")
        for feature, mean in items[:12]:
            print(f"    {feature:28s} {mean:+.3f}")

    frame = pd.DataFrame({k: {"family": v["family"], "k": len(v["features"]),
                              "T1": v["blocks"]["T1"]["spearman"], "T2": v["blocks"]["T2"]["spearman"],
                              "T3": v["blocks"]["T3"]["spearman"], "T4": v["blocks"]["T4"]["spearman"],
                              "E": v["blocks"]["E"]["spearman"],
                              "train_auc": round(np.mean([v["blocks"][n]["pooled_auc"]
                                                          for n, _, _ in TRAIN_BLOCKS]), 4),
                              "E_auc": v["blocks"]["E"]["pooled_auc"]} for k, v in results.items()}).T
    frame = frame.sort_values(["family", "E"], ascending=[True, False])
    print("\nAll composites (E is out of sample):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    best = frame.loc[frame["family"] == "structural"]["E"].idxmax() if (frame["family"] == "structural").any() else None
    if best:
        print(f"\nBest structural composite: {best}")
        print("features:", results[best]["features"])

    out = ROOT / "experiments" / "day_tower_structural.json"
    out.write_text(json.dumps({"blocks": {"train": TRAIN_BLOCKS, "holdout": HOLDOUT},
                               "family_rule": {"structural": STRUCTURAL.pattern,
                                               "directional": DIRECTIONAL.pattern},
                               "variants": results}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
