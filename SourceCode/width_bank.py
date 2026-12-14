"""Stabilise the three dispersion measurements using alternative cross sections."""
import numpy as np
import pandas as pd
from scipy.special import ndtri

from market_models import BASE, normal_scores
from regime_models import OUTCOMES

WIDTHS = ("ret_width", "turn_width", "both_width", "inner_width", "outer_width",
          "ret_strata", "turn_strata", "both_strata", "active_only", "range_active")
HYBRID = ("location_width", "wick_width", "location_active", "wick_active", "smooth_location")
CUTS = [10, 15, 20, 25, 30, 35, 40]
GUARDED = ("size_gate", "size_cap", "size_safe", "size_wick", "size_turn")
NAMES = (*WIDTHS, *HYBRID, *GUARDED)


def features(splits):
    columns = ["date_enc", "feature013", "feature011", "feature012", "feature002", "feature003", "up_lag0"]
    out = []
    for split in splits:
        df = pd.read_parquet(split + ".parquet", columns=columns)
        for date, g in df.groupby("date_enc"):
            rec = {"date_enc": int(date)}
            size = g.feature012.rank(pct=True).to_numpy()
            h, l = g.feature002, g.feature003
            ordinary = ((h > h.min()) & (l < l.max()) & (h != 0) & (l != 0)).to_numpy()
            active = ((g.up_lag0 >= 0) & (g.feature011 != 0) & (g.feature013 != 0)).to_numpy()
            masks = [active & (size > j / 4) & (size <= (j + 1) / 4) for j in range(4)]
            for key, col in (("r", "feature013"), ("t", "feature011")):
                x = g[col].to_numpy(float)
                q = np.array(CUTS) / 100.
                widths = np.diff(np.quantile(x, np.stack([q, 1 - q])), axis=0)[0]
                rec.update({f"w_{key}{cut}": width for cut, width in zip(CUTS, widths)})
                for idx, mask in enumerate([*masks, active, active & ordinary]):
                    if np.sum(mask) < 10:
                        raise ValueError("Too few stocks")
                    rec[f"g_{key}{idx}"] = np.ptp(np.quantile(x[mask], [.25, .75]))
            out.append(rec)
    result = pd.DataFrame(out).set_index("date_enc")
    assert result.index.is_unique and np.isfinite(result).all().all()
    return result


def adjust(train, future, price):
    if train.index.max() >= 250 or future.index.min() < train.index.max() + 2 or set(future) & set(OUTCOMES):
        raise ValueError("Check date order and target isolation")
    raw = normal_scores(future, {c: np.sort(train[c].to_numpy()) for c in BASE})
    cols = [k for k in train if k.startswith(("w_", "g_"))]
    scores = {}
    for c in cols:
        ref = np.sort(train[c].to_numpy())
        pos = np.searchsorted(ref, future[c].to_numpy(), side="right")
        scores[c] = ndtri(np.clip((pos - .5) / len(ref), 1e-4, .9999))

    def shift(j, prefix, cuts):
        key = ("r", "t")[j]
        new = np.mean([scores[f"{prefix}_{key}{k}"] for k in cuts], axis=0)
        return (new - raw[:, j]) / 6.

    changes = {"ret_width": shift(0, "w", CUTS), "turn_width": shift(1, "w", CUTS),
               "ret_strata": shift(0, "g", range(4)), "turn_strata": shift(1, "g", range(4))}
    for suffix in ("width", "strata"):
        changes["both_" + suffix] = changes["ret_" + suffix] + changes["turn_" + suffix]
    for key, prefix, cuts in [("inner_width", "w", [30, 35, 40]), ("outer_width", "w", [10, 15, 20]),
                              ("active_only", "g", [4]), ("range_active", "g", [5])]:
        changes[key] = shift(0, prefix, cuts) + shift(1, prefix, cuts)
    for key in ("location", "wick"):
        for suffix, source in [("width", "both_width"), ("active", "range_active")]:
            changes[key + "_" + suffix] = .5 * (price["candle_" + key] + changes[source])
    changes["smooth_location"] = .5 * (price.smooth_return + price.candle_location)
    # Follow-up ablations after the initial size-strata trial. The same
    # persistence transform is used in V5, V8, and the candle regressions.
    gate = 1 - np.tanh(np.maximum(future.persistence.to_numpy(), 0.) / .05)
    changes["size_gate"] = changes["both_strata"] * gate
    changes["size_cap"] = .20 * np.tanh(changes["both_strata"] / .20)
    changes["size_safe"] = changes["size_cap"] * gate
    changes["size_wick"] = .5 * (changes["size_gate"] + changes["wick_width"])
    changes["size_turn"] = .5 * (changes["size_gate"] + changes["turn_width"])
    return pd.DataFrame(changes, index=future.index)[list(NAMES)]
