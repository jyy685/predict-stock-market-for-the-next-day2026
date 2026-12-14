"""Alternative origins for sensitivity analysis. The underlying histories overlap."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import context_rank as cr
import graph_pairs as gp
import joint_v8 as v8
import joint_blend as jb
import two_tower as tt
from v10_baselines import CACHE, B

ALTERNATE = (75, 125, 175, 225)


def build():
    day, rows, local = v8.load()
    train = gp.panel("Train")
    target = pd.concat([train, gp.panel("Validation")], ignore_index=True)
    cols = tt.row_feature_list(train)
    CACHE.mkdir(exist_ok=True, parents=True)
    for start in ALTERNATE:
        end = start + 49
        print("Offset", start, end, flush=True)
        models = tt.fit_row_tower(train[train.date_enc <= start - 2], cols, "ranker_shallow")
        part = target[target.date_enc.between(start, end)]
        block = rows[rows.date_enc.between(start, end)]
        np.testing.assert_array_equal(part.sample_id, block.sample_id)
        rank = tt.within_day_z(part, tt.score_rows(models, part, cols, "ranker_shallow"))
        pred = v8.controls(day, rows, start, end, rank)
        raw, _ = cr.run(*v8.inputs(day, rows, local, start, end), tags=(v8.PRIMARY,))
        pred.update(raw)
        frame = block[["date_enc", "sample_id", "label"]].copy()
        frame[B] = jb.blend(day, block, pred)[B]
        frame.to_parquet(CACHE / f"offset_{start}.parquet", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        build()
