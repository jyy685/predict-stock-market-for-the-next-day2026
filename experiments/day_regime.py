"""Can the day tower detect which regime it is in, instead of betting on one?

Train (250 sessions) shows essentially no persistence in market breadth: the lag-1 autocorrelation
of the daily up-rate is about -0.04. Validation (25 sessions) shows +0.57, and there the pooled
metric is dominated by that persistence. A fixed-sign day score must therefore be wrong in one of
the two blocks.

The label lags make the regime measurable inside every panel day, test days included: `up_lag0..4`
are five *consecutive* sessions of each stock's realised up/down flag, so the cross-sectional
correlation between successive lags estimates how persistent the current market state is. This
script asks whether conditioning the day score on that local persistence repairs the sign problem.

Run: python -B experiments/day_regime.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)
LAGS = [f"up_lag{i}" for i in range(5)]


def day_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=np.sort(df["date_enc"].unique()))
    out.index.name = "date_enc"
    for k in range(5):
        out[f"b{k}"] = (df[f"up_lag{k}"] == 1).groupby(df["date_enc"]).mean()
    # Local persistence: cross-sectional correlation between adjacent sessions' up flags.
    frame = pd.DataFrame({f"l{k}": df[f"up_lag{k}"].to_numpy(dtype=np.float64)
                          for k in range(5)})
    frame["d"] = df["date_enc"].to_numpy()
    frame = frame[(frame[[f"l{k}" for k in range(5)]] >= 0).all(axis=1)]

    def stats(group: pd.DataFrame) -> pd.Series:
        values = {}
        for k in range(4):
            a = group[f"l{k}"].to_numpy()
            b = group[f"l{k + 1}"].to_numpy()
            if a.std() < 1e-9 or b.std() < 1e-9:
                values[f"ac{k}"] = np.nan
            else:
                values[f"ac{k}"] = float(np.corrcoef(a, b)[0, 1])
        return pd.Series(values)

    joined = frame.groupby("d").apply(stats, include_groups=False)
    joined["ac_mean"] = joined[[f"ac{k}" for k in range(4)]].mean(axis=1)
    joined["dispersion_flip"] = joined[[f"ac{k}" for k in range(4)]].std(axis=1)
    out = out.join(joined)
    out["n"] = df.groupby("date_enc").size()
    out["rate"] = df.groupby("date_enc")["label"].mean()
    return out


def regime_score(day: pd.DataFrame, kind: str, fit_end: int) -> pd.Series:
    """Combine today's breadth with the locally measured persistence, standardised on the fit window."""
    b0 = day["b0"]
    ac = day["ac_mean"]
    if kind == "b0":
        raw = b0
    elif kind == "b0_x_ac":
        # Persistence-weighted breadth: follows the local sign and strength of persistence.
        raw = b0 * ac
    elif kind == "b0_x_positive_ac":
        raw = b0 * ac.clip(lower=0.0)
    elif kind == "b0_x_sign":
        raw = b0 * np.sign(ac)
    elif kind == "b0_x_negative_ac":
        raw = -b0 * ac
    elif kind == "ac_only":
        raw = -ac
    elif kind == "b0_plus_b0ac":
        centre = ac.loc[day.index <= fit_end]
        raw = b0 + 0.5 * b0 * ((ac - centre.mean()) / centre.std())
    else:
        raise ValueError(kind)
    fit = raw.loc[raw.index <= fit_end]
    scale = fit.std()
    return (raw - fit.mean()) / (scale if scale > 1e-9 else 1.0)


def main() -> None:
    tables = {}
    for split in ("Train", "Validation"):
        df = pq.read_table(ROOT / f"{split}.parquet",
                           columns=["date_enc", *LAGS, "label"]).to_pandas()
        tables[split] = df
    day = pd.concat([day_frame(tables["Train"]), day_frame(tables["Validation"])])
    train, val = tables["Train"], tables["Validation"]

    print("Local persistence estimate by block (ac_mean):")
    for name, lo, hi in (("T1", 0, 99), ("B", 100, 149), ("C", 150, 199),
                         ("D", 200, 249), ("E", 250, 274)):
        mask = (day.index >= lo) & (day.index <= hi)
        segment = day.loc[mask, "ac_mean"]
        rho = spearmanr(segment.dropna(), day.loc[mask, "rate"].loc[segment.dropna().index]).statistic
        print(f"  {name}: mean={segment.mean():+.4f} sd={segment.std():.4f} "
              f"spearman(ac, today rate)={rho:+.3f}")

    results = {}
    for kind in ("b0", "b0_x_ac", "b0_x_positive_ac", "b0_x_sign",
                 "b0_x_negative_ac", "ac_only", "b0_plus_b0ac"):
        entry = {}
        for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
            official = first == OFFICIAL_FOLD[0]
            period = "official" if official else f"{first}-{last}"
            score = regime_score(day, kind, first - 2)
            frame = val if official else train.loc[train["date_enc"].between(first, last)]
            days = sorted(frame["date_enc"].unique())
            values = score.reindex(days)
            if values.isna().any():
                raise ValueError(f"{kind} missing scores")
            auc = roc_auc_score(frame["label"].to_numpy(),
                                frame["date_enc"].map(values.to_dict()).to_numpy())
            rho = float(spearmanr(values.to_numpy(), day.loc[days, "rate"].to_numpy()).statistic)
            entry[period] = {"pooled_auc": round(float(auc), 5), "spearman": round(rho, 4)}
        rolling = [entry[f"{a}-{b}"]["pooled_auc"] for a, b in ROLLING_FOLDS]
        entry["rolling_mean"] = round(float(np.mean(rolling)), 5)
        entry["rolling_worst"] = round(float(np.min(rolling)), 5)
        results[kind] = entry

    frame = pd.DataFrame({k: {"B": v["100-149"]["pooled_auc"], "C": v["150-199"]["pooled_auc"],
                              "D": v["200-249"]["pooled_auc"], "E": v["official"]["pooled_auc"],
                              "roll_mean": v["rolling_mean"], "roll_worst": v["rolling_worst"],
                              "B_rho": v["100-149"]["spearman"], "E_rho": v["official"]["spearman"]}
                          for k, v in results.items()}).T
    frame = frame.sort_values("roll_mean", ascending=False)
    print("\nRegime-aware day scores (pooled AUC per block):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_regime.json"
    out.write_text(json.dumps({"variants": results}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
