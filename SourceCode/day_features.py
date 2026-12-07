"""Day-level (water level) feature construction for the two-tower model.

Every column is computable from information published at the day-t close, because the
input panel holds only day-t observables plus label lags. The module writes one row per
trading date and caches the result so that model experiments stay cheap.

Two families are produced:
  * levels   -- cross-sectional summaries of day t (returns, turnover, dispersion, network).
  * deviations -- the same summaries expressed relative to their own trailing window, which
    removes slow drifts in the data (e.g. listing-count and industry-size trends) that would
    otherwise let a linear model "predict" a period by extrapolating a trend.

Usage: python -B SourceCode/day_features.py            # writes Features/day_table.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PANEL_COLS = ["date_enc", "Stk_enc", "feature001", "feature002", "feature003",
              "feature007", "feature008", "feature009", "feature010",
              "feature011", "feature012", "feature013", "feature014",
              "up_lag0", "up_lag1", "up_lag2", "up_lag3", "up_lag4"]
NET_COLS = ["date_enc", "Stk_enc", "sh_deg", "sh_wsum", "ind_deg", "ind_wsum",
            "ana_deg", "ana_wsum", "sh_nbr_chg", "ind_nbr_chg", "ana_nbr_chg",
            "sh_diff_chg", "ind_diff_chg", "ana_diff_chg", "sh_nbr_turn",
            "ind_nbr_turn", "ana_nbr_turn"]
NET_COLS += ["sh_has_nbr", "ind_has_nbr", "ana_has_nbr"]

# Columns that get trailing-window companions.
DEVIATION_BASE = [
    "chg_mean", "chg_med", "chg_sd", "chg_iqr", "chg_skew", "chg_q10", "chg_q90",
    "turn_mean", "turn_sd", "turn_iqr", "turn_q10", "turn_q90",
    "breadth_today", "size_mean", "liq_mean", "liq_sd",
    "high_ratio_mean", "low_ratio_mean", "hl_spread_mean", "intraday_drift",
    "chg_wmean", "chg_mean_minus_wmean",
    "ind_deg_mean", "ind_deg_sd", "ind_nbr_chg_mean", "ind_nbr_chg_sd",
    "sh_nbr_chg_mean", "ana_nbr_chg_mean", "sh_nbr_turn_mean", "sh_diff_chg_sd",
    "ana_diff_chg_sd", "ind_diff_chg_sd",
]
LAGS = (1, 2, 3, 5)
WINDOWS = (5, 10, 20, 60)


def load_panel(split: str, root: Path, net: pd.DataFrame) -> pd.DataFrame:
    cols = PANEL_COLS + ([] if split == "Test" else ["label"])
    df = pq.read_table(root / f"{split}.parquet", columns=cols).to_pandas()
    df = df.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
    if df["sh_deg"].isna().any():
        raise ValueError(f"{split}: network features missing after merge")
    return df


def load_network(root: Path) -> pd.DataFrame:
    return pq.read_table(root / "Features" / "network_features.parquet",
                         columns=NET_COLS).to_pandas()


def build_day_table(df: pd.DataFrame, labeled: bool) -> pd.DataFrame:
    """Cross-sectional summaries of day-t observables, one row per date_enc."""
    store: dict[str, pd.Series] = {}
    dates = df["date_enc"]
    index = np.sort(dates.unique())

    if labeled:
        store["n"] = df.groupby("date_enc", sort=True).size()
        store["rate"] = df.groupby("date_enc", sort=True)["label"].mean()

    chg = df["feature013"]
    turn = df["feature011"]
    liq = df["feature014"]
    size = df["feature012"]

    def put(name: str, series: pd.Series) -> None:
        store[name] = series.reindex(index)

    # Price-action levels and dispersion.
    for name, series in (("chg", chg), ("turn", turn), ("liq", liq), ("size", size)):
        g = series.groupby(dates, sort=True)
        put(f"{name}_mean", g.mean())
        put(f"{name}_sd", g.std())
        put(f"{name}_med", g.median())
        if name in ("chg", "turn"):
            put(f"{name}_q10", g.quantile(0.10))
            put(f"{name}_q90", g.quantile(0.90))
            put(f"{name}_iqr", g.quantile(0.75) - g.quantile(0.25))
            put(f"{name}_skew", g.skew())
    for name, series in (("open_ratio", df["feature001"]), ("high_ratio", df["feature002"]),
                         ("low_ratio", df["feature003"]), ("hl_spread", df["feature002"] - df["feature003"])):
        g = series.groupby(dates, sort=True)
        put(f"{name}_mean", g.mean())
        put(f"{name}_sd", g.std())

    # Breadth: today's realised up-share and the previous five label-based shares.
    put("breadth_today", (chg > 0).astype(np.float64).groupby(dates, sort=True).mean())
    for k in range(5):
        put(f"breadth_prev{k}", (df[f"up_lag{k}"] == 1).groupby(dates, sort=True).mean())

    # Tail mass of today's return distribution.
    for thresh in (0.02, 0.05, 0.09):
        tag = int(round(thresh * 100))
        put(f"up_big{tag}", (chg > thresh).groupby(dates, sort=True).mean())
        put(f"dn_big{tag}", (chg < -thresh).groupby(dates, sort=True).mean())

    put("intraday_drift", (1.0 / df["feature001"] - 1.0).groupby(dates, sort=True).mean())

    # Size weighting: does the move come from large caps?
    weight = pd.Series(size.to_numpy(dtype=np.float64), index=df.index)
    chg_series = pd.Series(chg.to_numpy(dtype=np.float64), index=df.index)
    put("chg_wmean", (chg_series * weight).groupby(dates, sort=True).sum()
        / weight.groupby(dates, sort=True).sum())

    # Valuation regime.
    for col in ("feature007", "feature008", "feature009", "feature010"):
        put(f"{col}_med", df[col].groupby(dates, sort=True).median())

    # Network structure and neighbourhood aggregates.
    for col in ("sh_deg", "ind_deg", "ana_deg", "sh_wsum", "ind_wsum", "ana_wsum"):
        g = df[col].groupby(dates, sort=True)
        put(f"{col}_mean", g.mean())
        put(f"{col}_sd", g.std())
    for prefix in ("sh", "ind", "ana"):
        for suffix in ("nbr_chg", "nbr_turn", "diff_chg"):
            col = f"{prefix}_{suffix}"
            g = df[col].groupby(dates, sort=True)
            put(f"{col}_mean", g.mean())
            put(f"{col}_sd", g.std())
        put(f"{prefix}_coverage", df[f"{prefix}_has_nbr"].groupby(dates, sort=True).mean())
    put("net_disagree", store["ana_nbr_chg_mean"] - store["ind_nbr_chg_mean"])

    # Network resonance: cross-sectional correlation of own vs neighbourhood return.
    own = df["feature013"].to_numpy(dtype=np.float64)
    for prefix in ("sh", "ind", "ana"):
        nbr = df[f"{prefix}_nbr_chg"].to_numpy(dtype=np.float64)
        frame = pd.DataFrame({"d": dates.to_numpy(), "own": own, "nbr": nbr}).replace(
            [np.inf, -np.inf], np.nan).dropna()

        def corr(group: pd.DataFrame) -> float:
            if len(group) < 50 or group["own"].std() == 0 or group["nbr"].std() == 0:
                return np.nan
            return float(np.corrcoef(group["own"], group["nbr"])[0, 1])

        put(f"{prefix}_resonance", frame.groupby("d").apply(corr, include_groups=False))

    table = pd.DataFrame(store, index=index)
    table.index.name = "date_enc"
    return table


def add_history(table: pd.DataFrame) -> pd.DataFrame:
    """Trailing-window companions plus trend-free deviations."""
    index = table.index
    store: dict[str, np.ndarray] = {c: table[c].to_numpy() for c in table.columns}
    for col in DEVIATION_BASE:
        if col not in table.columns:
            continue
        base = table[col]
        for lag in LAGS:
            store[f"{col}_lag{lag}"] = base.shift(lag).to_numpy()
        for window in WINDOWS:
            mean = base.rolling(window).mean()
            store[f"{col}_ma{window}"] = mean.to_numpy()
            scale = base.rolling(window).std()
            safe = scale.where(scale > 1e-12)
            store[f"{col}_z{window}"] = ((base - mean) / safe).to_numpy()
            # Ratio form is better behaved for strictly positive, multiplicative series.
            if (table[col].dropna() > 0).all():
                store[f"{col}_rel{window}"] = (base / mean.replace(0, np.nan) - 1.0).to_numpy()
    out = pd.DataFrame(store, index=index)
    out.index.name = "date_enc"
    # Spread of the realised breadth over recent days: how choppy the regime is.
    out["breadth_vol20"] = out["breadth_today"].rolling(20).std()
    return out


def build_all(root: Path, with_test: bool = True) -> pd.DataFrame:
    net = load_network(root)
    frames = []
    for split in ("Train", "Validation") + (("Test",) if with_test else ()):
        panel = load_panel(split, root, net)
        table = build_day_table(panel, labeled=split != "Test")
        table["split"] = split
        frames.append(table)
        del panel
    del net
    combined = pd.concat(frames)
    if combined.index.duplicated().any():
        raise ValueError("date_enc overlaps across splits")
    return add_history(combined)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root)
    parser.add_argument("--output", type=Path, default=root / "Features" / "day_table.parquet")
    args = parser.parse_args()
    table = build_all(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(table.reset_index(), preserve_index=False), args.output)
    print(f"saved {args.output}: {table.shape[0]} days x {table.shape[1]} columns")


if __name__ == "__main__":
    main()
