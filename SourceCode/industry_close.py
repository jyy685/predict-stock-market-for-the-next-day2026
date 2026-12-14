"""Cross-industry breadth, close concentration and size-matched controls."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.csgraph import connected_components

import snapshot_features as sf
import two_tower as tt

CACHE = Path("outputs/v9_industry.csv")
BREADTH = ["sector_votes", "sector_imbalance", "sector_leaders",
           "leader_participation", "tail_skew", "common_move"]
CLOSE = ["high_cluster", "low_cluster", "close_votes", "close_split",
         "hot_close", "close_breadth"]


def summarize(sector, signals):
    n = np.bincount(sector)
    keep = n >= 10
    if not keep.any():
        raise ValueError("No eligible industries")
    # The same universe and cutoffs apply to actual and permuted assignments.
    totals = np.stack([np.bincount(sector, weights=x) for x in signals], axis=1)[keep]
    count = n[keep]
    weights = count / count.sum()
    mean = totals.sum(0) / count.sum()
    # Stabilise smaller industries by a prior of ten stocks at the market mean.
    group = (totals + 10 * mean) / (count[:, None] + 10)
    up, high, low, big, small, hot, adv, lag = group.T

    def concentration(values):
        return float(np.sum(weights * np.abs(values - weights @ values)) /
                     max(weights @ values, .01))

    pressure = high - low
    return dict(sector_votes=np.mean(up > 0) - np.mean(up < 0),
                sector_imbalance=up.mean() - mean[0],
                sector_leaders=np.mean(big - small),
                leader_participation=np.mean((big > 0) & (small > 0)) - np.mean((big < 0) & (small < 0)),
                tail_skew=concentration(adv) - concentration(lag),
                common_move=np.sqrt(weights @ (up - mean[0]) ** 2),
                high_cluster=concentration(high), low_cluster=concentration(low),
                close_votes=np.mean(np.sign(pressure)),
                close_split=np.mean(pressure) - (mean[1] - mean[2]),
                hot_close=hot.mean() - mean[5],
                close_breadth=np.mean(pressure * np.sign(up)))


def one_day(panel, sector, seed):
    flag = panel.up_lag0.to_numpy()
    sign = np.where(flag >= 0, 2. * flag - 1, 0.)
    size = sf.rank(panel.feature012.to_numpy())
    turn = sf.rank(panel.feature011.to_numpy())
    ret = sf.rank(panel.feature013.to_numpy())
    h, l, o = panel[["feature002", "feature003", "feature001"]].to_numpy().T
    good = (h != 0) & (l != 0) & (o != 0)
    high = (good & (h == h.min()) & (l != l.max())).astype(float)
    low = (good & (l == l.max()) & (h != h.min())).astype(float)
    signals = [sign, high, low, sign * (size > .7), sign * (size < .3),
               (high - low) * (turn > .8), ret > .9, ret < .1]
    true = summarize(sector, signals)
    # Randomise industry within each size decile while preserving group sizes.
    rng = np.random.default_rng(seed)
    buckets = [np.flatnonzero((10 * size).astype(int) == k) for k in range(10)]
    placebo = []
    for _ in range(5):
        shuffled = sector.copy()
        for idx in buckets:
            shuffled[idx] = rng.permutation(sector[idx])
        np.testing.assert_array_equal(np.bincount(shuffled), np.bincount(sector))
        placebo.append(summarize(shuffled, signals))
    typical = {key: np.mean([p[key] for p in placebo]) for key in true}
    return {**true, **{"excess_" + k: true[k] - typical[k] for k in true},
            **{"null_" + k: placebo[0][k] - np.mean([p[k] for p in placebo[1:]]) for k in true}}


def build():
    graph = pq.ParquetFile("Relation.parquet", read_dictionary=["relation"])
    records = []
    columns = ["date_enc", "Stk_enc", "up_lag0", *tt.DAILY]
    for split in ("Train", "Validation", "Test"):
        panel = pd.read_parquet(split + ".parquet", columns=columns).sort_values(["date_enc", "Stk_enc"])
        for date, g in panel.groupby("date_enc"):
            mat = next(sf.graph_matrices(graph, date, g))
            labels = connected_components(mat, directed=False)[1]
            records.append(dict(date_enc=int(date), **one_day(g, labels, sf.SEED + int(date))))
            if date % 50 == 0:
                print("Industries", date, flush=True)
    out = pd.DataFrame(records).set_index("date_enc")
    np.testing.assert_array_equal(out.index, np.arange(293))
    assert np.isfinite(out).all().all()
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(CACHE, lineterminator="\n")


if __name__ == "__main__":
    build()
