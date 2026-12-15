"""V23. Opening leadership and closing response, one historical snapshot at a time."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

CACHE = Path("outputs/v23")
SEED = 231215
PERMUTATIONS = 16
KEYS = ["date_enc", "Stk_enc", "sample_id"]
PRICE = ["v_gap", "v_intra", "v_ret", "v_range", "v_size", "v_location", "v_missing"]
LEGACY = ["breadth", "mean5", "base_chg_iqr", "base_turn_iqr", "base_liq_sd"]
CONTROLS = [*LEGACY, "gap_median", "intra_median", "ret_iqr", "range_median", "turn_iqr"]
CHANNELS = ("industry", "bridge")
SIGNALS = ("catch", "retreat", "close")
TAGS = ["real"] + [f"null{k:02d}" for k in range(PERMUTATIONS)]
FORBIDDEN = {"label", "rate", "stay", "bounce", "positives", "V21"}


def require_features(table):
    if FORBIDDEN.intersection(table):
        raise ValueError("Outcomes and old scores cannot enter feature computation")


def rank(x):
    return (rankdata(x) - .5) / len(x)


def iqr(x):
    return float(np.ptp(np.quantile(x, [.25, .75])))


def signal_columns(tag, channels=CHANNELS):
    return [f"{tag}_{lane}_{f}" for lane in channels for f in SIGNALS]


def relation_matrices(table, stocks, date):
    """Simplify each unordered pair to one undirected edge in the given layer."""
    if date < 0 or date > 274 or not np.all(table["date_enc"].to_numpy() == date):
        raise ValueError("Unmatched historical graph")
    ids = pd.Index(stocks)
    if not ids.is_unique:
        raise ValueError("Duplicate stock in graph")
    dictionary = table["relation"].combine_chunks()
    categories = dictionary.dictionary.to_pylist()
    layer = dictionary.indices.to_numpy()
    industry, analysts = (categories.index(name) for name in ("industry", "analyst"))
    keep = (layer == industry) | (layer == analysts)
    src, dst = (ids.get_indexer(table[k].to_numpy()[keep]) for k in ("Stk_enc1", "Stk_enc2"))
    layer, weight = layer[keep], table["weight"].to_numpy()[keep].astype(float)
    ok = (src >= 0) & (dst >= 0) & (src != dst) & (weight > 0)
    shape = (len(ids), len(ids))

    def make(code):
        eligible = ok & (layer == code)
        data = np.log1p(weight[eligible]) if code == analysts else np.ones(eligible.sum())
        base = csr_matrix((data, (src[eligible], dst[eligible])), shape=shape)
        return base.maximum(base.T).tocsr()

    sector = connected_components(make(industry), directed=False)[1]
    return sector, make(analysts)


def split_roles(sector, size, degree, valid):
    """Within industry, rank by size plus degree. Row order breaks exact ties."""
    n = np.bincount(sector, weights=valid.astype(int))
    active = valid & (n[sector] >= 12)
    inds = np.flatnonzero(active)
    if not len(inds):
        raise ValueError("No eligible industry")
    total = size + rank(degree)
    inds = inds[np.lexsort((inds, -total[inds], sector[inds]))]
    starts = np.r_[True, sector[inds[1:]] != sector[inds[:-1]]]
    pos = np.arange(len(inds))
    order = pos - np.maximum.accumulate(np.where(starts, pos, 0))
    leaders = np.zeros(len(active), dtype=bool)
    leaders[inds] = order < np.ceil(.25 * n[sector[inds]])
    return leaders, active & ~leaders


def operators(sector, analyst, leaders, followers):
    """Rows receive from columns. Sources and destinations are disjoint in both operators."""
    if (leaders & followers).any():
        raise ValueError("Leader cannot be a follower")
    src = np.flatnonzero(leaders)
    dst = np.flatnonzero(followers)
    rows = np.arange(len(dst))
    cols = np.arange(len(src))
    membership = csr_matrix((np.ones(len(src)), (sector[src], cols)),
                            shape=(int(sector.max()) + 1, len(src)))
    inside = membership[sector[dst]].tocsr()
    raw = analyst[dst][:, src].tocoo()
    mask = sector[dst[raw.row]] != sector[src[raw.col]]
    outside = csr_matrix((raw.data[mask], (raw.row[mask], raw.col[mask])), shape=raw.shape)
    result = {}
    for key, op in zip(CHANNELS, (inside, outside), strict=True):
        sums = np.asarray(op.sum(axis=1)).ravel()
        good = rows[sums > 0]
        if not len(good):
            raise ValueError(f"No usable recipient in {key}")
        matrix = op[good].multiply((1. / sums[good])[:, None]).tocsr()
        np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1., atol=1e-10, rtol=0)
        result[key] = (dst[good], matrix)
    return src, result


def permutations(channel, sector, size, degree, volume, rng, count=PERMUTATIONS):
    """Only reassign leader identities, holding graph weights, followers and role sets fixed."""
    size_bin, degree_bin, turn_bin = (np.floor(3. * x).astype(int) for x in (size, rank(degree), rank(volume)))
    if channel == "industry":
        strata = 9*size_bin + 3*degree_bin + turn_bin
    elif channel == "bridge":
        strata = 3*sector + size_bin
    else:
        raise ValueError("Unknown transmission channel")
    position = np.arange(len(size))
    maps = [position]
    for _ in range(count):
        if channel == "bridge":
            # Degree-ranked blocks of up to eight inside a sector and size stratum.
            order = np.lexsort((rng.random(len(size)), degree, strata))
            first = np.r_[True, np.diff(strata[order]) != 0]
            offset = position - np.maximum.accumulate(np.where(first, position, 0))
            blocks = np.cumsum(first) * len(position) + offset // 8
        else:
            order = np.argsort(strata, kind="stable")
            blocks = strata[order]
        choice = np.lexsort((rng.random(len(size)), blocks))
        mapping = np.empty_like(position)
        mapping[order] = order[choice]
        if not np.array_equal(strata[mapping], strata):
            raise ValueError("Permutation changed a matching stratum")
        maps.append(mapping)
    return np.column_stack(maps)


def measures(g, b, a, pressure):
    """Signed catch-up and leader retreat in opening-shock units, plus closing pressure."""
    s = np.sign(g)
    amplitude = np.abs(g)
    caught = s * np.minimum(amplitude, np.maximum(0., s * b))
    retreat = s * np.minimum(amplitude, np.maximum(0., -s * a))
    close = amplitude * pressure
    return np.column_stack([v.mean(axis=0) for v in (caught, retreat, close)])


def snapshot(block, edges, date, seed=SEED):
    require_features(block)
    if (block.date_enc.nunique() != 1 or block.date_enc.iloc[0] != date or date > 274
            or block.Stk_enc.duplicated().any() or not block.Stk_enc.is_monotonic_increasing):
        raise ValueError("Only a single ordered historical snapshot is accepted")
    if not np.isfinite(block[PRICE + ["turn_grid"]].to_numpy()).all():
        raise ValueError("Non-finite input")
    valid = block.v_missing.to_numpy() == 0.
    if valid.mean() < .9:
        raise ValueError("Insufficient price coverage")
    sector, analyst = relation_matrices(edges, block.Stk_enc, date)
    degree = np.diff(analyst.indptr)
    size = block.v_size.to_numpy(float)
    leaders, followers = split_roles(sector, size, degree, valid)
    src, ops = operators(sector, analyst, leaders, followers)
    volume = block.turn_grid.to_numpy(float)
    gap, intra, change, swing, loc = (
        block[k].to_numpy(float) for k in ("v_gap", "v_intra", "v_ret", "v_range", "v_location")
    )
    out = dict(date_enc=date, gap_median=np.median(gap[valid]), intra_median=np.median(intra[valid]),
               ret_iqr=iqr(change[valid]), range_median=np.median(swing[valid]),
               turn_iqr=iqr(volume[valid]), rows=len(block), valid=int(valid.sum()), leaders=len(src),
               followers=int(followers.sum()), industries=len(np.unique(sector[src])))
    unit = max(np.median(np.abs(change[valid])), .005)
    gap, intra = np.clip(gap / unit, -3., 3.), np.clip(intra / unit, -3., 3.)
    weight = 1. + .5 * np.tanh((volume - np.median(volume[valid])) / max(out["turn_iqr"], 1e-8))
    for j, (channel, (dst, op)) in enumerate(ops.items()):
        rng = np.random.default_rng(seed + 1000*j + int(date))
        swap = permutations(channel, sector[src], size[src], degree[src], volume[src], rng)
        source = src[swap]
        # Holding the target fixed makes each column an explicit relationship placebo.
        lead, body = np.split(op @ np.column_stack([gap[source], intra[source]]), 2, axis=1)
        z = measures(lead - gap[dst, None], intra[dst, None], body, (weight * loc)[dst, None])
        for name, v in zip(TAGS, z, strict=True):
            out.update(zip(signal_columns(name, (channel,)), v, strict=True))
        out[f"{channel}_targets"] = len(dst)
        out[f"{channel}_edges"] = op.nnz
        out[f"{channel}_moved"] = float(np.mean(source[:, 1:] != src[:, None]))
        out[f"{channel}_sector_shift"] = float(np.mean(sector[source[:, 1:]] != sector[src, None]))
        out[f"{channel}_coverage"] = len(dst) / len(block)
        effective = np.asarray(op.sum(axis=0)).ravel()
        out[f"{channel}_weight_moved"] = float(
            np.average(np.mean(source[:, 1:] != src[:, None], axis=1), weights=effective))
    return out


def load_nodes(split):
    if split not in ("Train", "Validation"):
        raise ValueError("Historical splits only")
    frame = pd.read_parquet(f"outputs/v14/{split}_features.parquet", columns=KEYS + PRICE)
    flow = pd.read_parquet(f"outputs/v19/{split}_node.parquet", columns=KEYS + ["turn_grid"])
    for field in KEYS:
        np.testing.assert_array_equal(frame[field], flow[field])
    frame["turn_grid"] = flow.turn_grid.to_numpy()
    if frame.sample_id.duplicated().any() or not frame.date_enc.is_monotonic_increasing:
        raise ValueError("Invalid panel order")
    return frame


def build(split):
    frame = load_nodes(split)
    expected = np.arange(250) if split == "Train" else np.arange(250, 275)
    np.testing.assert_array_equal(frame.date_enc.unique(), expected)
    graph = pq.ParquetFile("Relation.parquet", read_dictionary=["relation"])
    result = []
    for d, block in frame.groupby("date_enc", sort=True):
        rel = graph.read_row_group(int(d), use_threads=False)
        result.append(snapshot(block, rel, int(d)))
        if d % 50 == 0:
            print("V23 snapshots", split, d, flush=True)
    table = pd.DataFrame(result).set_index("date_enc")
    day = pd.read_parquet("outputs/market_v5/daily.parquet", columns=LEGACY,
                          filters=[("date_enc", ">=", int(expected[0])),
                                   ("date_enc", "<=", int(expected[-1]))])
    table = table.join(day, validate="1:1")
    np.testing.assert_array_equal(table.index, expected)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Invalid daily data")
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_parquet(CACHE / f"{split}_transmission.parquet")
    print(split, table.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true", help="Build the separate validation snapshot table")
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        build("Train")
        if args.validation:
            build("Validation")
