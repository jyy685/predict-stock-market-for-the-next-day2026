"""Extract leak-free daily economic network features from Relation.parquet.

Processes Relation.parquet day by day (one row group per date_enc), treating
all three relation types (shareholder, industry, analyst) as undirected edges
and aggregating only same-day observable stock features (never next-day labels).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


RELATIONS = {
    "shareholder": "sh",
    "industry": "ind",
    "analyst": "ana",
}
PANEL_COLS = [
    "date_enc",
    "Stk_enc",
    "up_lag0",
    "feature011",
    "feature012",
    "feature013",
    "feature014",
]


def load_panel_observables(data_dir: Path) -> pd.DataFrame:
    """Load same-day observable columns across Train, Validation, and Test."""
    frames = [
        pq.read_table(data_dir / f"{split}.parquet", columns=PANEL_COLS).to_pandas()
        for split in ("Train", "Validation", "Test")
    ]
    panel = pd.concat(frames, ignore_index=True)
    if panel.duplicated(["date_enc", "Stk_enc"]).any():
        raise ValueError("Duplicate (date_enc, Stk_enc) keys found across panels.")
    return panel


def aggregate_relation_day(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    active_stocks: np.ndarray,
    present_mask: np.ndarray,
    vals: dict[str, np.ndarray],
    max_stk: int,
    prefix: str,
) -> dict[str, np.ndarray]:
    """Aggregate undirected weighted neighbor statistics for one relation on one day."""
    n_nodes = max_stk + 1
    both_present = present_mask[u] & present_mask[v]
    u = u[both_present]
    v = v[both_present]
    w = w[both_present].astype(np.float64, copy=False)

    deg = np.zeros(n_nodes, dtype=np.int32)
    wsum = np.zeros(n_nodes, dtype=np.float64)
    nbr_chg = np.zeros(n_nodes, dtype=np.float64)
    nbr_turn = np.zeros(n_nodes, dtype=np.float64)
    nbr_mkt = np.zeros(n_nodes, dtype=np.float64)
    nbr_liq = np.zeros(n_nodes, dtype=np.float64)
    nbr_up0_sum = np.zeros(n_nodes, dtype=np.float64)
    nbr_up0_w = np.zeros(n_nodes, dtype=np.float64)

    if len(u) > 0:
        src = np.concatenate([u, v])
        dst = np.concatenate([v, u])
        wt = np.concatenate([w, w])

        deg = np.bincount(src, minlength=n_nodes).astype(np.int32)
        wsum = np.bincount(src, weights=wt, minlength=n_nodes)

        chg_dst = vals["feature013"][dst]
        turn_dst = vals["feature011"][dst]
        mkt_dst = vals["feature012"][dst]
        liq_dst = vals["feature014"][dst]
        up0_dst = vals["up_lag0"][dst]
        up0_valid = up0_dst >= 0

        nbr_chg = np.bincount(src, weights=wt * chg_dst, minlength=n_nodes)
        nbr_turn = np.bincount(src, weights=wt * turn_dst, minlength=n_nodes)
        nbr_mkt = np.bincount(src, weights=wt * mkt_dst, minlength=n_nodes)
        nbr_liq = np.bincount(src, weights=wt * liq_dst, minlength=n_nodes)
        if up0_valid.any():
            nbr_up0_sum = np.bincount(
                src[up0_valid], weights=wt[up0_valid] * up0_dst[up0_valid], minlength=n_nodes
            )
            nbr_up0_w = np.bincount(src[up0_valid], weights=wt[up0_valid], minlength=n_nodes)

    s = active_stocks
    d_s = deg[s]
    w_s = wsum[s]
    has_nbr = (d_s > 0).astype(np.int8)
    safe_w = np.where(w_s > 0, w_s, 1.0)

    mean_chg = np.where(w_s > 0, nbr_chg[s] / safe_w, 0.0).astype(np.float32)
    mean_turn = np.where(w_s > 0, nbr_turn[s] / safe_w, 0.0).astype(np.float32)
    mean_mkt = np.where(w_s > 0, nbr_mkt[s] / safe_w, 0.0).astype(np.float32)
    mean_liq = np.where(w_s > 0, nbr_liq[s] / safe_w, 0.0).astype(np.float32)

    up0_w_s = nbr_up0_w[s]
    mean_up0 = np.where(up0_w_s > 0, nbr_up0_sum[s] / np.where(up0_w_s > 0, up0_w_s, 1.0), 0.5).astype(
        np.float32
    )

    self_chg = vals["feature013"][s].astype(np.float32)
    self_turn = vals["feature011"][s].astype(np.float32)
    diff_chg = np.where(d_s > 0, self_chg - mean_chg, 0.0).astype(np.float32)
    diff_turn = np.where(d_s > 0, self_turn - mean_turn, 0.0).astype(np.float32)

    return {
        f"{prefix}_deg": d_s,
        f"{prefix}_wsum": w_s.astype(np.float32),
        f"{prefix}_has_nbr": has_nbr,
        f"{prefix}_nbr_chg": mean_chg,
        f"{prefix}_nbr_turn": mean_turn,
        f"{prefix}_nbr_mkt": mean_mkt,
        f"{prefix}_nbr_liq": mean_liq,
        f"{prefix}_nbr_up0": mean_up0,
        f"{prefix}_diff_chg": diff_chg,
        f"{prefix}_diff_turn": diff_turn,
    }


def build_network_features(data_dir: Path, output_path: Path) -> None:
    t0 = time.perf_counter()
    panel = load_panel_observables(data_dir)
    max_stk = int(panel["Stk_enc"].max())
    n_nodes = max_stk + 1

    by_day = {int(day): grp for day, grp in panel.groupby("date_enc", sort=True)}
    rel_file = pq.ParquetFile(data_dir / "Relation.parquet")

    # Map each date_enc to row group indices in case a date spans multiple groups.
    day_to_rgs: dict[int, list[int]] = {}
    for rg_idx in range(rel_file.num_row_groups):
        dates_rg = rel_file.read_row_group(rg_idx, columns=["date_enc"])["date_enc"].to_numpy()
        unique_d = np.unique(dates_rg)
        for d in unique_d:
            day_to_rgs.setdefault(int(d), []).append(rg_idx)

    out_chunks: list[pd.DataFrame] = []
    for day, grp in sorted(by_day.items()):
        active_stocks = grp["Stk_enc"].to_numpy(dtype=np.int32)
        present_mask = np.zeros(n_nodes, dtype=bool)
        present_mask[active_stocks] = True

        vals: dict[str, np.ndarray] = {}
        for col in ("up_lag0", "feature011", "feature012", "feature013", "feature014"):
            arr = np.zeros(n_nodes, dtype=np.float64)
            arr[active_stocks] = grp[col].to_numpy(dtype=np.float64)
            vals[col] = arr

        rg_indices = day_to_rgs.get(day, [])
        if rg_indices:
            rel_tbl = rel_file.read_row_groups(rg_indices)
            rel_df = rel_tbl.to_pandas()
            if len(rg_indices) > 1 or (rel_df["date_enc"] != day).any():
                rel_df = rel_df.loc[rel_df["date_enc"] == day]
        else:
            rel_df = pd.DataFrame(columns=["Stk_enc1", "Stk_enc2", "relation", "weight"])

        day_cols: dict[str, np.ndarray] = {
            "date_enc": np.full(len(active_stocks), day, dtype=np.int32),
            "Stk_enc": active_stocks,
        }
        rel_series = rel_df["relation"].to_numpy()
        u_all = rel_df["Stk_enc1"].to_numpy(dtype=np.int32)
        v_all = rel_df["Stk_enc2"].to_numpy(dtype=np.int32)
        w_all = rel_df["weight"].to_numpy(dtype=np.float32)

        for rel_name, prefix in RELATIONS.items():
            mask = rel_series == rel_name
            day_cols.update(
                aggregate_relation_day(
                    u_all[mask],
                    v_all[mask],
                    w_all[mask],
                    active_stocks,
                    present_mask,
                    vals,
                    max_stk,
                    prefix,
                )
            )
        out_chunks.append(pd.DataFrame(day_cols))

        if day % 50 == 0 or day == max(by_day):
            elapsed = time.perf_counter() - t0
            print(f"Processed date_enc={day:>3d} ({elapsed:.1f}s)", flush=True)

    result = pd.concat(out_chunks, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(result, preserve_index=False), output_path)
    print(f"Saved {len(result):,} rows x {result.shape[1]} cols to {output_path} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root)
    parser.add_argument("--output", type=Path, default=root / "Features" / "network_features.parquet")
    args = parser.parse_args()
    build_network_features(args.data, args.output)


if __name__ == "__main__":
    main()
