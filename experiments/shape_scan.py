"""Cross-sectional shape of *all* 342 features as market-direction candidates.

V135 scanned 1,848 cross-sectional moments but only for the eleven price-volume fields.
The other 331 features were never summarised at the day level. Because every feature is
standardised within a day (mean 0, sd 1), only the shape of its cross-section is available
at the day level -- that is exactly what this script measures.

For each day it writes, per feature: IQR, skewness, kurtosis, q10/q90, median, MAD,
fraction above 1 / below -1 / beyond 2 sigma, and the tail-ratio. Saves
``Features/shape_daily.parquet`` (293 rows x ~3,400 columns).

Run:  .venv/Scripts/python.exe -B experiments/shape_scan.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FEATURES = [f"feature{i:03d}" for i in range(1, 343)]


def day_stats(block: np.ndarray) -> np.ndarray:
    """block: (n_stocks, 342) -> (12 stats * 342) flattened."""
    q10, q25, q50, q75, q90 = np.quantile(block, [0.10, 0.25, 0.50, 0.75, 0.90], axis=0)
    absx = np.abs(block)
    return np.vstack([
        q75 - q25,
        (block ** 3).mean(axis=0),
        (block ** 4).mean(axis=0),
        q10, q90, q50,
        np.median(absx, axis=0),
        absx.mean(axis=0),
        (block > 1).mean(axis=0),
        (block < -1).mean(axis=0),
        (absx > 2).mean(axis=0),
        (q90 - q50) / np.maximum(q50 - q10, 1e-6),
    ])


STAT_NAMES = ["iqr", "skew", "kurt", "q10", "q90", "med", "mad", "meanabs",
              "above1", "below1", "beyond2", "tailratio"]


def main() -> None:
    started = time.perf_counter()
    frames = []
    for split in ("Train", "Validation", "Test"):
        t = pq.read_table(ROOT / f"{split}.parquet", columns=["date_enc", *FEATURES])
        dates = t.column("date_enc").to_numpy()
        x = np.empty((t.num_rows, len(FEATURES)), dtype=np.float32)
        for i, name in enumerate(FEATURES):
            x[:, i] = t.column(name).to_numpy().astype(np.float32)
        cols = [f"{f}_{s}" for s in STAT_NAMES for f in FEATURES]
        block_rows, block_days = [], []
        for day in np.unique(dates):
            mask = dates == day
            block_rows.append(day_stats(x[mask].astype(np.float64)).ravel())
            block_days.append(int(day))
        frames.append(pd.DataFrame(np.vstack(block_rows), index=block_days, columns=cols))
        print(f"{split}: {len(block_days)} days, elapsed {time.perf_counter() - started:.0f}s")
        del x, t

    frame = pd.concat(frames).sort_index()
    frame.index.name = "date_enc"
    frame.to_parquet(ROOT / "Features" / "shape_daily.parquet")
    print(frame.shape, f"total {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
