"""Can panel stock-days be matched back into the anonymous K-line library?

Why this matters
----------------
The panel carries only same-day observables plus five label lags, and on test days those lags
refer to sessions >=12 apart. ``Kline_history.npz`` holds 200,000 anonymised 10-day windows with
named channels and 5-bin quantile codes. If a panel stock-day can be identified inside that
library, the matched window contributes the five sessions *beyond* the lag window -- history the
panel cannot reconstruct on sparse test days -- with no look-ahead, because the match pins the
window's edge row to the panel day itself.

The audit
---------
Five of the six channels are computable from same-day panel features:
    return        feature013
    body          1 - feature001                (close-open)/close
    upper_shadow  feature002 - max(feature001, 1)
    lower_shadow  min(feature001, 1) - feature003
    amplitude     feature002 - feature003
``opening_gap`` needs the previous close and cannot be rebuilt, so matching uses the other five.

A candidate match must reproduce, on the day row, the five-code vector, and must be *consistent*
with the five known up/down labels on the adjacent rows. A library code of 2 means "middle fifth"
and is compatible with either direction, so each panel row is looked up over all 2^5 ambiguity
combinations.

Unknowns swept: shadow definition (absolute vs normalised by amplitude), binning convention
(per-day cross-sectional vs pooled quantiles), and window orientation (row 0 = oldest vs newest).
A permutation control gives the null match rate.

Run: python -B experiments/kline_match_audit.py
"""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DAYS = (180, 200, 220, 240, 260, 280)  # 4 train, 1 validation, 1 test-like day
CHANNELS = ("return", "body", "upper_shadow", "lower_shadow", "amplitude")
LIB_INDEX = (0, 2, 3, 4, 5)  # skip opening_gap (channel 1)


def panel_channels(group: pd.DataFrame, normalised: bool) -> pd.DataFrame:
    open_ = group["feature001"].to_numpy(dtype=np.float64)
    high = group["feature002"].to_numpy(dtype=np.float64)
    low = group["feature003"].to_numpy(dtype=np.float64)
    body = 1.0 - open_
    upper = high - np.maximum(open_, 1.0)
    lower = np.minimum(open_, 1.0) - low
    amplitude = high - low
    if normalised:
        safe = np.where(amplitude > 1e-9, amplitude, np.nan)
        body, upper, lower = body / safe, upper / safe, lower / safe
    return pd.DataFrame({"return": group["feature013"].to_numpy(dtype=np.float64),
                         "body": body, "upper_shadow": upper,
                         "lower_shadow": lower, "amplitude": amplitude},
                        index=group.index)


def bin_quantile(values: np.ndarray, edges: np.ndarray | None = None) -> np.ndarray:
    """0 = lowest fifth ... 4 = highest; NaN -> 2 (neutral)."""
    out = np.full(len(values), 2, dtype=np.int64)
    ok = np.isfinite(values)
    if ok.sum() < 10:
        return out
    if edges is None:
        ranks = pd.Series(values[ok]).rank(method="first", pct=True).to_numpy()
        out[ok] = np.clip((ranks * 5).astype(np.int64), 0, 4)
    else:
        out[ok] = np.clip(np.searchsorted(edges, values[ok]), 0, 4)
    return out


def library_index(library: np.ndarray, orientation: str) -> tuple[dict, np.ndarray]:
    """Split the library into a lookup on the day-edge row plus adjacent direction bits."""
    day_row = library[:, -1, :] if orientation == "oldest_first" else library[:, 0, :]
    if orientation == "oldest_first":
        lag_rows = library[:, 5:10, 0]        # oldest..newest of the five lag days
    else:
        lag_rows = library[:, 0:5, 0]         # newest..oldest
    codes = day_row[:, LIB_INDEX]
    bits = np.where(lag_rows <= 1, 0, np.where(lag_rows >= 3, 1, 2))
    return codes, bits


def build_lookup(codes: np.ndarray, bits: np.ndarray) -> dict:
    lookup: dict[tuple, int] = {}
    for row in range(len(codes)):
        key = (tuple(codes[row].tolist()), tuple(bits[row].tolist()))
        lookup[key] = lookup.get(key, 0) + 1
    return lookup


def count_matches(lookup: dict, code_row: tuple, panel_bits: tuple) -> int:
    """Sum over every way the library may be 'ambiguous' (bin 2) at each lag position."""
    total = 0
    for mask in itertools.product((0, 1), repeat=len(panel_bits)):
        bits = tuple(2 if mask[i] else panel_bits[i] for i in range(len(panel_bits)))
        total += lookup.get((code_row, bits), 0)
    return total


def main() -> None:
    store = np.load(ROOT / "Kline_history.npz", allow_pickle=True)
    library = store["library_x"]
    names = [str(x) for x in store["channel_names"]]
    print(f"library {library.shape}; channels={names}; bins={int(store['n_bins'])}")

    columns = ["date_enc", "feature001", "feature002", "feature003", "feature013",
               *[f"up_lag{i}" for i in range(5)]]
    frames = []
    for split in ("Train", "Validation", "Test"):
        table = pq.read_table(ROOT / f"{split}.parquet", columns=columns).to_pandas()
        table = table.loc[table["date_enc"].isin(SAMPLE_DAYS)]
        if len(table):
            frames.append(table)
    panel = pd.concat(frames, ignore_index=True)
    print(f"panel sample: {len(panel):,} rows over {panel['date_enc'].nunique()} days")

    lookups = {}
    for orientation in ("oldest_first", "newest_first"):
        codes, bits = library_index(library, orientation)
        lookups[orientation] = build_lookup(codes, bits)
        print(f"  {orientation}: distinct keys={len(lookups[orientation]):,}")

    results = {}
    for normalised in (False, True):
        values = {day: panel_channels(group, normalised)
                  for day, group in panel.groupby("date_enc", sort=True)}
        pooled = pd.concat(values.values(), ignore_index=True)
        pooled_edges = {c: np.quantile(pooled[c].to_numpy()[np.isfinite(pooled[c].to_numpy())],
                                       [0.2, 0.4, 0.6, 0.8]) for c in CHANNELS}

        for convention in ("per_day", "global"):
            for orientation in ("oldest_first", "newest_first"):
                lookup = lookups[orientation]
                total_rows, hits, uniques, match_total = 0, 0, 0, 0
                for day, group in panel.groupby("date_enc", sort=True):
                    if day not in values:
                        continue
                    lags = group[[f"up_lag{i}" for i in range(5)]].to_numpy()
                    valid = (lags >= 0).all(axis=1)
                    if valid.sum() < 100:
                        continue
                    group, lags = group[valid], lags[valid]
                    channels = values[day].loc[group.index]
                    binned = pd.DataFrame({
                        c: bin_quantile(channels[c].to_numpy(),
                                        None if convention == "per_day" else pooled_edges[c])
                        for c in CHANNELS})
                    bit_matrix = lags.astype(np.int64)
                    if orientation == "oldest_first":
                        bit_matrix = bit_matrix[:, ::-1]  # up_lag4..up_lag0 = oldest..newest
                    for row in range(len(group)):
                        code_row = tuple(binned.iloc[row].to_numpy().tolist())
                        matches = count_matches(lookup, code_row, tuple(bit_matrix[row].tolist()))
                        total_rows += 1
                        hits += matches > 0
                        uniques += matches == 1
                        match_total += matches
                label = f"{'norm' if normalised else 'abs'}|{convention}|{orientation}"
                results[label] = {"rows": total_rows,
                                  "hit_rate": round(hits / max(total_rows, 1), 5),
                                  "unique_rate": round(uniques / max(total_rows, 1), 5),
                                  "mean_candidates": round(match_total / max(total_rows, 1), 2)}
                print(f"  {label:34s} rows={total_rows:>6d} hit={hits / max(total_rows, 1):.5f} "
                      f"unique={uniques / max(total_rows, 1):.5f} "
                      f"candidates/row={match_total / max(total_rows, 1):.2f}")

    # Permutation control under the configuration that scored best.
    best = max((k for k in results), key=lambda k: results[k]["hit_rate"])
    print(f"\nbest configuration: {best}")
    rng = np.random.default_rng(20261208)
    _, convention, orientation = best.split("|")
    lookup = lookups[orientation]
    values = {day: panel_channels(group, False) for day, group in panel.groupby("date_enc", sort=True)}
    control_rows, control_hits, control_total = 0, 0, 0
    for day, group in panel.groupby("date_enc", sort=True):
        lags = group[[f"up_lag{i}" for i in range(5)]].to_numpy()
        valid = (lags >= 0).all(axis=1)
        if valid.sum() < 100:
            continue
        group, lags = group[valid], lags[valid]
        channels = values[day].loc[group.index]
        binned = pd.DataFrame({c: bin_quantile(channels[c].to_numpy()) for c in CHANNELS})
        shuffled = binned.apply(lambda col: rng.permutation(col.to_numpy()))
        bit_matrix = lags[:, ::-1] if orientation == "oldest_first" else lags
        for row in range(len(group)):
            code_row = tuple(shuffled.iloc[row].to_numpy().tolist())
            matches = count_matches(lookup, code_row, tuple(bit_matrix[row].tolist()))
            control_rows += 1
            control_hits += matches > 0
            control_total += matches
    results["permutation_control"] = {
        "rows": control_rows,
        "hit_rate": round(control_hits / max(control_rows, 1), 5),
        "mean_candidates": round(control_total / max(control_rows, 1), 2)}
    print(f"permutation control: hit={control_hits / max(control_rows, 1):.5f} "
          f"candidates/row={control_total / max(control_rows, 1):.2f}")

    out = ROOT / "experiments" / "kline_match_audit.json"
    out.write_text(json.dumps({"library_shape": list(library.shape), "channels": names,
                               "sample_days": list(SAMPLE_DAYS), "results": results,
                               "best_configuration": best}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
