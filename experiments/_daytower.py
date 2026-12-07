"""Shared day-tower laboratory: market state, score variants, and purged CV splits.

Kept in one place so the gating, reweighting and cross-validation experiments all score
exactly the same way. Nothing here looks forward in time: every helper takes the set of fit
days explicitly, and rank normalisation / standardisation are always fitted on those days only.

Conventions
-----------
* ``disp3`` is the dispersion composite validated earlier (chg_iqr, turn_iqr, liq_sd).
* ``breadth`` is the decaying average of the last five sessions' label-lag up-rates.
* ``ac`` is the regime probe: mean correlation between adjacent label lags, i.e. how
  persistent the market state was over the five sessions ending on that day.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit, ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
LAGS = [f"up_lag{i}" for i in range(5)]
DISPERSION = ("chg_iqr", "turn_iqr", "liq_sd")
STATE = ("ac_smooth10", "ac", "chg_iqr", "turn_iqr", "liq_sd")
DECAY = 0.5
BLOCKS = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249), ("E", 250, 274))
TRAIN_BLOCKS = BLOCKS[:3]
HOLDOUT = BLOCKS[3]


def _regime_probe(split: str) -> pd.Series:
    df = pq.read_table(ROOT / f"{split}.parquet", columns=["date_enc", *LAGS]).to_pandas()
    frame = pd.DataFrame({f"l{k}": df[f"up_lag{k}"].to_numpy(dtype=np.float64) for k in range(5)})
    frame["d"] = df["date_enc"].to_numpy()
    frame = frame[(frame[[f"l{k}" for k in range(5)]] >= 0).all(axis=1)]

    def stats(group: pd.DataFrame) -> float:
        values = []
        for k in range(4):
            a = group[f"l{k}"].to_numpy()
            b = group[f"l{k + 1}"].to_numpy()
            if a.std() > 1e-9 and b.std() > 1e-9:
                values.append(float(np.corrcoef(a, b)[0, 1]))
        return float(np.mean(values)) if values else np.nan

    out = frame.groupby("d").apply(stats, include_groups=False)
    out.index.name = "date_enc"
    return out


def load_state() -> pd.DataFrame:
    """Per-day frame: dispersion levels, breadth history, regime probe, target, row counts."""
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= HOLDOUT[2]].copy()
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    day["breadth_decay"] = sum(DECAY ** k * day[f"breadth_prev{k}"] for k in range(5))
    probe = pd.concat([_regime_probe("Train"), _regime_probe("Validation")])
    day["ac"] = probe.reindex(day.index)
    day["ac_smooth10"] = day["ac"].rolling(10, min_periods=4).mean()
    missing = [c for c in (*DISPERSION, *STATE, "breadth_decay") if c not in day.columns]
    if missing:
        raise ValueError(f"day table missing columns: {missing}")
    return day


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    reference = values.loc[fit_index].dropna().to_numpy()
    if len(reference) < 20:
        raise ValueError("fit window too short for rank normalisation")
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = np.clip((positions - 0.5) / len(ordered), 1e-4, 1 - 1e-4)
    return pd.Series(ndtri(scaled), index=values.index)


def standardise(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    reference = values.loc[fit_index]
    scale = reference.std()
    if not np.isfinite(scale) or scale < 1e-9:
        return pd.Series(0.0, index=values.index)
    return (values - reference.median()) / scale


def dispersion_score(day: pd.DataFrame, fit_index: pd.Index) -> pd.Series:
    return sum(rank_normal(day[c], fit_index) for c in DISPERSION) / len(DISPERSION)


def breadth_score(day: pd.DataFrame, fit_index: pd.Index) -> pd.Series:
    return rank_normal(day["breadth_decay"], fit_index)


def fixed_gate_score(day: pd.DataFrame, fit_index: pd.Index,
                     weight_breadth: float = 0.25, scale: float = 0.05) -> pd.Series:
    gate = np.tanh(day["ac_smooth10"].fillna(0.0) / scale)
    return dispersion_score(day, fit_index) + weight_breadth * gate * breadth_score(day, fit_index)


def gated_design(day: pd.DataFrame, fit_index: pd.Index) -> pd.DataFrame:
    """Regressors for a market-guided gate: breadth plus breadth x market-state interactions."""
    dispersion = dispersion_score(day, fit_index)
    breadth = breadth_score(day, fit_index)
    frame = pd.DataFrame({"dispersion": dispersion, "breadth": breadth})
    for column in STATE:
        state = standardise(day[column], fit_index).fillna(0.0)
        frame[f"{column}_x_breadth"] = state * breadth
        frame[column] = state
    # Early sessions have no regime probe yet; a neutral zero keeps them usable.
    return frame.fillna(0.0)


def similarity_weights(day: pd.DataFrame, fit_index: pd.Index, eval_index: pd.Index,
                       bandwidth: float | None = None) -> pd.Series:
    """DDG-DA-style reweighting: emphasise training days whose market state resembles the
    evaluation block. The evaluation block's state is same-day observable information, so
    this is available at prediction time and is not leakage."""
    state_fit = pd.DataFrame({c: standardise(day[c], fit_index) for c in STATE}).loc[fit_index].fillna(0.0)
    state_eval = pd.DataFrame({c: standardise(day[c], fit_index) for c in STATE}).loc[eval_index].fillna(0.0)
    centroid = state_eval.mean(axis=0).to_numpy()
    spread = state_eval.std(axis=0).replace(0, 1.0).to_numpy()
    if bandwidth is None:
        bandwidth = 1.5
    distance = (((state_fit.to_numpy() - centroid) / spread) ** 2).sum(axis=1)
    weights = np.exp(-0.5 * distance / bandwidth ** 2)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    # Kish normalisation keeps the effective sample size comparable across folds.
    weights = weights / weights.mean()
    return pd.Series(weights, index=state_fit.index)


def pooled_auc(day: pd.DataFrame, score: pd.Series, days: list[int]) -> float:
    present = [d for d in days if d in score.index]
    counts = day.loc[present, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[present, "rate"] * day.loc[present, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    values = score.loc[present].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite day score")
    return float(roc_auc_score(labels, np.repeat(values, counts)))


def residual_rank(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Ranks after removing the linear calendar trend, so a shared drift cannot fake a signal."""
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
    """Trend-controlled association with the target and the feature's own calendar drift."""
    mask = (day.index >= lo) & (day.index <= hi)
    x_raw = day.loc[mask, feature].to_numpy(dtype=float)
    y_raw = day.loc[mask, "target"].to_numpy(dtype=float)
    ok = np.isfinite(x_raw) & np.isfinite(y_raw)
    if ok.sum() < 15 or np.nanstd(x_raw[ok]) < 1e-12:
        return np.nan, np.nan
    x, y = x_raw[ok], y_raw[ok]
    t = np.arange(len(x), dtype=float)
    return partial_rho(x, y, t), float(spearmanr(x, t).statistic)


def purged_combinations(days: np.ndarray, n_blocks: int = 8, k_test: int = 2,
                        embargo: int = 1):
    """Combinatorial purged CV: every combination of k_test blocks is held out, and the
    sessions immediately around each held-out block are embargoed from training."""
    edges = np.array_split(np.sort(days), n_blocks)
    for combo in combinations(range(n_blocks), k_test):
        test_days = np.concatenate([edges[i] for i in combo])
        banned = set()
        for i in combo:
            banned.add(int(edges[i][0]) - embargo)
            banned.add(int(edges[i][-1]) + embargo)
        held = set(test_days.tolist())
        train_days = np.array([d for d in days if d not in held and d not in banned])
        yield train_days, test_days
