"""Day-level PCA structure of the cross-section as a market-direction candidate.

Why
---
The single-statistic scan in V135 enumerated 1,848 cross-sectional moments of eleven
price-volume fields but never decomposed the feature cross-section itself. Since every
feature is standardised within a day, the only surviving information at the day level is the
*shape* of the day's cross-section, and the eigenvalue spectrum of the 342x342 feature
correlation matrix is a compact summary of that shape that the moment scan does not contain.

For each day this script computes the spectrum of the feature correlation matrix (all 342
features, and the 11 price-volume fields alone) and reduces it to a handful of scalars:
first-eigenvalue share, effective rank, top-5 share, lambda2/lambda1, sum of eigenvalues,
and the number of eigenvalues above one. Writes ``Features/pca_daily.csv``.

Run:  .venv/Scripts/python.exe -B experiments/pca_market.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES = [f"feature{i:03d}" for i in range(1, 343)]
PRICE_VOLUME = [f"feature{i:03d}" for i in (1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14)]


def spectrum_stats(eigenvalues: np.ndarray) -> dict[str, float]:
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    if total <= 0:
        return {}
    share = eigenvalues / total
    entropy = float(-(share * np.log(np.where(share > 0, share, 1.0))).sum())
    return {
        "l1": float(eigenvalues[0]),
        "l1_share": float(share[0]),
        "l2": float(eigenvalues[1]),
        "l2_over_l1": float(eigenvalues[1] / max(eigenvalues[0], 1e-12)),
        "top5_share": float(share[:5].sum()),
        "top10_share": float(share[:10].sum()),
        "effective_rank": float(np.exp(entropy)),
        "total_variance": total,
        "n_above_one": float((eigenvalues > 1).mean()),
        "spectral_entropy": entropy,
    }


def per_day(table: pd.DataFrame, dates: np.ndarray, columns: list[str], prefix: str) -> dict:
    x = table[:, [FEATURES.index(c) for c in columns]].astype(np.float32)
    out: dict[int, dict[str, float]] = {}
    for day in np.unique(dates):
        mask = dates == day
        block = x[mask]
        sd = block.std(axis=0, dtype=np.float64)
        sd[sd < 1e-8] = np.nan
        keep = np.isfinite(sd)
        if keep.sum() < 3:
            continue
        z = (block[:, keep] - block[:, keep].mean(0, dtype=np.float64)) / sd[keep]
        corr = (z.T @ z) / (z.shape[0] - 1)
        eigenvalues = np.linalg.eigvalsh(corr.astype(np.float64))[::-1]
        row = spectrum_stats(eigenvalues)
        row["n_features"] = int(keep.sum())
        out[int(day)] = {f"{prefix}_{k}": v for k, v in row.items()}
    return out


def main() -> None:
    started = time.perf_counter()
    frames = []
    for split in ("Train", "Validation", "Test"):
        t = pq.read_table(ROOT / f"{split}.parquet", columns=["date_enc", *FEATURES])
        dates = t.column("date_enc").to_numpy()
        table = np.empty((t.num_rows, len(FEATURES)), dtype=np.float32)
        for i, name in enumerate(FEATURES):
            table[:, i] = t.column(name).to_numpy().astype(np.float32)
        rows = per_day(table, dates, FEATURES, "pca_all")
        rows_pv = per_day(table, dates, PRICE_VOLUME, "pca_pv")
        for day, vals in rows.items():
            vals.update(rows_pv.get(day, {}))
            frames.append({"date_enc": day, **vals})
        print(f"{split}: {len(rows)} days, elapsed {time.perf_counter() - started:.0f}s")
        del table, t

    frame = pd.DataFrame(frames).sort_values("date_enc").set_index("date_enc")
    frame.to_csv(ROOT / "Features" / "pca_daily.csv")
    print(frame.shape)
    print(frame.describe().T[["mean", "std", "min", "max"]].round(4).to_string())
    print(f"total {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
