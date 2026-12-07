"""Build day-level structural features from Relation.parquet.

The project so far only used neighbour *averages* of same-day stock features, so the network's
own structure was never a signal. This script summarises each day's network directly: how many
edges and nodes, how unequal the weights and degrees are, and -- the interesting part -- how
much the graph churned relative to the previous session (new-edge share and weight correlation
on surviving edges).

Layout note: Relation.parquet holds one row group per date_enc (293 groups, ~757k edges each),
so a single streaming pass produces the whole daily table.

Caveat recorded for later: ``new_share`` and ``w_corr`` compare against the *previous panel
day*. Train and validation days are consecutive sessions, but test days are >=12 sessions
apart, so on test these two columns measure churn over a longer gap. They are therefore built
and tested separately from the calendar-free level columns.

Run: python -B experiments/network_structure.py [--rebuild]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RELATIONS = ("shareholder", "industry", "analyst")
OUT = ROOT / "Features" / "network_daily.csv"


def edge_codes(u: np.ndarray, v: np.ndarray, base: int) -> np.ndarray:
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    return lo * base + hi


def summarise(codes: np.ndarray, weights: np.ndarray, nodes: np.ndarray, base: int) -> dict:
    order = np.argsort(codes, kind="stable")
    codes_sorted = codes[order]
    weights_sorted = weights[order]
    unique_codes, inverse = np.unique(codes_sorted, return_inverse=True)
    # Average duplicate pairs so each undirected edge contributes one weight.
    sums = np.bincount(inverse, weights=weights_sorted, minlength=len(unique_codes))
    counts = np.bincount(inverse, minlength=len(unique_codes))
    edge_w = sums / counts
    degree = np.bincount(nodes, minlength=base)
    degree = degree[degree > 0]
    return {
        "edges": int(len(unique_codes)),
        "nodes": int(len(degree)),
        "w_mean": float(edge_w.mean()),
        "w_sd": float(edge_w.std()),
        "w_max": float(edge_w.max()),
        "w_q90": float(np.quantile(edge_w, 0.90)),
        "w_gt1_share": float((edge_w > 1.0).mean()),
        "deg_mean": float(degree.mean()),
        "deg_sd": float(degree.std()),
        "deg_max": float(degree.max()),
        "_codes": unique_codes,
        "_weights": edge_w,
    }


def churn(prev: dict | None, current: dict) -> dict:
    if prev is None:
        return {"new_share": np.nan, "w_corr": np.nan, "w_absdiff": np.nan}
    a, b = prev["_codes"], current["_codes"]
    common, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    new_share = 1.0 - len(common) / max(len(b), 1)
    if len(common) > 100:
        wa, wb = prev["_weights"][ia], current["_weights"][ib]
        w_corr = float(np.corrcoef(wa, wb)[0, 1]) if wa.std() > 1e-12 and wb.std() > 1e-12 else np.nan
        w_absdiff = float(np.abs(wb - wa).mean())
    else:
        w_corr, w_absdiff = np.nan, np.nan
    return {"new_share": new_share, "w_corr": w_corr, "w_absdiff": w_absdiff}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.exists() and not args.rebuild:
        print(f"{args.output} exists; pass --rebuild to regenerate")
        return

    started = time.perf_counter()
    handle = pq.ParquetFile(ROOT / "Relation.parquet")
    base = 4000  # Stk_enc upper bound from the panel audit; keeps codes collision-free
    rows = []
    previous: dict[str, dict] = {}
    for index in range(handle.num_row_groups):
        frame = handle.read_row_group(index, columns=["date_enc", "Stk_enc1", "Stk_enc2",
                                                      "relation", "weight"]).to_pandas()
        day = int(frame["date_enc"].to_numpy()[0])
        if frame["date_enc"].nunique() != 1:
            raise ValueError(f"row group {index} spans several dates")
        relation = frame["relation"].to_numpy()
        u = frame["Stk_enc1"].to_numpy(dtype=np.int32)
        v = frame["Stk_enc2"].to_numpy(dtype=np.int32)
        w = frame["weight"].to_numpy(dtype=np.float64)
        row = {"date_enc": day}
        keep = {}
        for name in RELATIONS:
            mask = relation == name
            if not mask.any():
                continue
            cu = u[mask]
            cv = v[mask]
            stats = summarise(edge_codes(cu, cv, base), w[mask],
                              np.concatenate([cu, cv]), base)
            change = churn(previous.get(name), stats)
            keep[name] = {"_codes": stats.pop("_codes"), "_weights": stats.pop("_weights")}
            for key, value in {**stats, **change}.items():
                row[f"{name}_{key}"] = value
        previous = keep
        rows.append(row)
        if index % 50 == 0:
            print(f"  date_enc={day:>3d} ({time.perf_counter() - started:.0f}s)", flush=True)

    table = pd.DataFrame(rows).sort_values("date_enc").reset_index(drop=True)
    level_cols = [c for c in table.columns if not c.endswith(("_new_share", "_w_corr", "_w_absdiff"))]
    table["edges_total"] = table[[c for c in level_cols if c.endswith("_edges")]].sum(axis=1)
    table["new_share_mean"] = table[[c for c in table.columns if c.endswith("_new_share")]].mean(axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"\nsaved {args.output}: {table.shape[0]} days x {table.shape[1]} columns "
          f"in {time.perf_counter() - started:.0f}s")
    print(table.head(3).to_string())


if __name__ == "__main__":
    main()
