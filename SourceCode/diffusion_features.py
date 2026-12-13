"""Observable network dynamics and empirical market distributions, one snapshot at a time."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.csgraph import connected_components
from scipy.special import entr
from threadpoolctl import threadpool_limits

import snapshot_features as sf
import two_tower as tt

CACHE = Path("outputs/regime_v6")
SHUFFLES = 3
QUANTILES = (np.arange(41) + .5) / 41
ANGLES = np.arange(12) * np.pi / 12
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
# Fixed paired sine/cosine Fourier features approximate a Gaussian kernel.
FREQUENCIES = np.random.default_rng(sf.SEED).normal(size=(5, 96)) / 1.6


def distribution(g):
    values = g[["feature013", "feature011", "feature014", "feature001", "feature012"]]
    x = np.clip(values.to_numpy(float), -6, 6)
    quantiles = np.quantile(x[:, :2] @ DIRECTIONS, QUANTILES, axis=0)
    phase = x @ FREQUENCIES
    embedding = np.r_[np.cos(phase).mean(0), np.sin(phase).mean(0)] / np.sqrt(phase.shape[1])
    return quantiles.ravel(), embedding


def sector_stats(sector, up):
    mass = np.bincount(sector, weights=up.astype(float))
    weights = mass / max(mass.sum(), 1)
    count = np.bincount(sector)
    participation = mass / count
    return dict(entropy=entr(weights).sum() / np.log(max(len(count), 2)),
                hhi=weights @ weights, sector_majority=np.mean(participation[count >= 10] > .5))


def layer(matrix, sector, size, flags, industry, rng):
    """Relabel nodes within matched strata, keeping the entire graph topology fixed."""
    degree = np.diff(matrix.indptr)
    core = sf.rank(degree) > .8
    periphery = sf.rank(degree) <= .5
    maps = [np.arange(len(size))]
    for _ in range(SHUFFLES):
        maps.append(sf.matched_permutation(sector, size, degree, industry, rng))
    # Columns for the four labelings share one sparse matrix multiplication.
    histories = np.column_stack([flags[m] for m in maps])
    valid = (histories >= 0).astype(float)
    up = (histories == 1).astype(float)
    positives, totals = np.split(matrix @ np.column_stack([up, valid]), 2, axis=1)
    neighbors = positives / np.maximum(totals, 1e-12)
    output = []
    for k, mapping in enumerate(maps):
        cols = slice(k * 5, k * 5 + 5)
        known = valid[:, cols].astype(bool)
        is_up = up[:, cols].astype(bool)
        active = known & (totals[:, cols] > 0)
        fraction = neighbors[:, cols]
        # Conditional exposure gap is zero when neighbor states are independent of own state.
        share_up = (fraction * is_up * active).sum(0) / np.maximum((is_up & active).sum(0), 1)
        share_down = (fraction * ~is_up * active).sum(0) / np.maximum((~is_up & active).sum(0), 1)
        exposure = share_up - share_down
        today = is_up[:, 0]
        ids = np.flatnonzero(today)
        largest = 0.
        if len(ids):
            graph = matrix[ids][:, ids]
            _, component = connected_components(graph, directed=False)
            largest = np.bincount(component).max() / len(ids)
        gap = sf.average(today, core & known[:, 0]) - sf.average(today, periphery & known[:, 0])
        # Re-index to stock order before comparing exposures from different networks.
        inverse = np.argsort(mapping)
        local = np.where(active[:, 0], fraction[:, 0] - today.mean(), 0.)[inverse]
        stats = dict(assort=exposure[0], speed=exposure[0] - exposure[1:].mean(),
                     core_gap=gap, giant=largest)
        if industry:
            stats.update(sector_stats(sector, today))
        output.append((stats, local))
    return output


def network_features(graph, date, g):
    rng = np.random.default_rng(sf.SEED + 5000 + int(date))
    size = sf.rank(g.feature012.to_numpy()) - .5
    flags = g[tt.LAGS].to_numpy(float)
    records = [{} for _ in range(SHUFFLES + 1)]
    layers = [[] for _ in records]
    for key, matrix in zip(sf.SHORT, sf.graph_matrices(graph, date, g), strict=True):
        if key == "ind":
            sector = connected_components(matrix, directed=False)[1]
        for k, (stats, local) in enumerate(layer(matrix, sector, size, flags, key == "ind", rng)):
            records[k].update({key + "_" + name: value for name, value in stats.items()})
            layers[k].append(local)
    for item, signals in zip(records, layers):
        a = np.column_stack(signals)
        item["agreement"] = np.mean((a > 0).all(1) | (a < 0).all(1))
        item["exposure_spread"] = a.std(axis=1).mean()
    result = {}
    for key, actual in records[0].items():
        result["real_" + key] = actual
        result["null_" + key] = np.mean([r[key] for r in records[1:]])
    return result


def build(test_only=False):
    graph = pq.ParquetFile("Relation.parquet", read_dictionary=["relation"])
    records, transport, kernels = [], [], []
    for split in (("Test",) if test_only else ("Train", "Validation", "Test")):
        panel = sf.raw_panel(split).drop(columns="label", errors="ignore")
        panel = panel.sort_values(["date_enc", "Stk_enc"])
        for date, g in panel.groupby("date_enc"):
            records.append(dict(date_enc=int(date), **network_features(graph, date, g)))
            quantiles, embedding = distribution(g)
            transport.append(quantiles)
            kernels.append(embedding)
            if date % 25 == 0:
                print("diffusion and distribution", date, flush=True)
    table = pd.DataFrame(records).set_index("date_enc")
    for key, data in (("w", transport), ("k", kernels)):
        block = pd.DataFrame(np.array(data), index=table.index).add_prefix(key + "_")
        table = table.join(block, validate="1:1")
    np.testing.assert_array_equal(table.index, np.arange(275 if test_only else 0, 293))
    assert np.isfinite(table.to_numpy()).all()
    if not test_only:
        CACHE.mkdir(exist_ok=True, parents=True)
        table.to_parquet(CACHE / "features.parquet")
    return table


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        build()
