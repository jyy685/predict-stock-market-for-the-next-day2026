"""V15. Construct historical within-industry analyst contrasts, one snapshot at a time."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import snapshot_features as sf

CACHE = Path("outputs/v15")
SEED = 151215
SHUFFLES = 4
FLAGS = [f"up_lag{i}" for i in range(5)]
FIELDS = ["Stk_enc", "date_enc", "sample_id", *FLAGS, "feature011", "feature012", "feature013"]
STOCK = ["gap", "history", "ret_gap", "turn_gap", "exposed", "lead", "trail", "wave", "pulse"]
MARKET = ["core_gap", "core_ret", "core_turn", "wave", "pressure", "flux", "excess", "coherence"]
LAYERS = ["analyst"] + [f"null{i}" for i in range(SHUFFLES)]


def links(table, date, g):
    """Only edge existence matters. Both economic relationships are undirected."""
    if date < 0 or date > 274 or not np.all(table["date_enc"].to_numpy() == date):
        raise ValueError("Invalid graph snapshot")
    relation = table["relation"].combine_chunks()
    indicator = relation.indices.to_numpy()
    names = relation.dictionary.to_pylist()
    sectors, coverage = (names.index(k) for k in ("industry", "analyst"))
    keep = (indicator == sectors) | (indicator == coverage)
    ids = pd.Index(g.Stk_enc)
    i, j = (ids.get_indexer(table[k].to_numpy()[keep]) for k in ("Stk_enc1", "Stk_enc2"))
    valid = (i >= 0) & (j >= 0) & (i != j) & (table["weight"].to_numpy()[keep] > 0)
    relation = indicator[keep]

    def matrix(mask):
        a = csr_matrix((np.ones(mask.sum(), dtype=bool), (i[mask], j[mask])), shape=(len(g), len(g)))
        return a.maximum(a.T)

    industry = matrix(valid & (relation == sectors))
    sector = connected_components(industry, directed=False)[1]
    analyst = matrix(valid & (relation == coverage))
    degree = np.diff(analyst.indptr)
    within = matrix(valid & (relation == coverage) & (sector[i] == sector[j]))
    return sector, degree, within.astype(float)


def group_sum(values, group):
    x = np.zeros((group.max() + 1, values.shape[1]))
    np.add.at(x, group, values)
    return x[group]


def contrast(values, totals, matrix, sector, pc=3.0):
    """Compute neighbor minus non-neighbor within a sector, excluding the recipient.

    The prior adds pc units at the leave-one-out sector mean to each side.
    An unavailable contrast receives exactly zero.
    """
    connected = matrix @ values
    conn_n = matrix @ totals
    outside = group_sum(values, sector) - values - connected
    out_n = group_sum(totals, sector) - totals - conn_n
    if np.any(out_n < 0) or np.any(conn_n < 0):
        raise ValueError("Invalid edge set or source counts")
    peer = (connected + outside) / np.maximum(conn_n + out_n, 1)
    raw = (connected + pc * peer) / np.maximum(conn_n + pc, 1)
    counter = (outside + pc * peer) / np.maximum(out_n + pc, 1)
    observed = (conn_n > 0) & (out_n > 0)
    return (raw - counter) * observed, observed


def transfer(gap, response, eligibility):
    """Estimate past four transitions inside this snapshot, without future labels."""
    x = gap[:, 1:5] * eligibility[:, :4]
    y = response[:, :4] * eligibility[:, :4]
    # Prior equivalent to a 0.10-rms exposure per stock per transition.
    return float(np.sum(x * y) / (np.sum(x * x) + 0.01 * x.size))


def layer(values, totals, sector, degree, matrix, mapping):
    if not np.array_equal(sector[mapping], sector):
        raise ValueError("Sector changed by placebo")
    v, n = values[mapping], totals[mapping]
    valid = n[:, :5]
    center = v[:, :5] - valid * v[:, :5].sum(0) / np.maximum(valid.sum(0), 1)
    # Degree ranks are computed from the full analyst graph before restricting to industry.
    influence = (rankdata(degree) - .5) / len(degree)
    source = (influence > .67).astype(float)
    target = (influence <= .67).astype(float)
    base, observed = contrast(v, n, matrix, sector)
    forward, _ = contrast(v[:, :5] * source[:, None], valid * source[:, None], matrix, sector)
    reverse, _ = contrast(v[:, :5] * target[:, None], valid * target[:, None], matrix, sector)
    forward *= target[:, None]
    reverse *= source[:, None]
    flow = transfer(base, center, valid)
    downstream = transfer(forward, center, valid)
    upstream = transfer(reverse, center, valid)
    projected = forward[:, 0] * downstream + reverse[:, 0] * upstream
    residual = v - n * group_sum(v, sector) / np.maximum(group_sum(n, sector), 1)
    # Degree-weighted contrasts are industry-centered. Exclude a missing sign.
    diff = (influence - .5) @ residual / len(n)
    day = dict(zip(MARKET, [diff[0], diff[5], diff[6], flow, projected.mean(),
                           downstream - upstream, np.mean(base[:, 0] * center[:, 0]),
                           np.mean(base[:, 0] * base[:, 1])], strict=True))
    stocks = np.column_stack([base[:, 0], base[:, 1:5].mean(1), base[:, 5], base[:, 6],
                              observed[:, 0], forward[:, 0], reverse[:, 0], projected,
                              base[:, 0] * flow])[np.argsort(mapping)]
    day["coverage"] = observed[:, 0].mean()
    day["moved"] = (mapping != np.arange(len(mapping))).mean()
    return day, stocks


def snapshot(g, table, date):
    if "label" in g or not g.date_enc.eq(date).all() or g.Stk_enc.duplicated().any():
        raise ValueError("Only contemporaneous unlabeled rows allowed")
    sector, degree, matrix = links(table, date, g)
    flags = g[FLAGS].to_numpy(float)
    good = flags >= 0
    signs = np.where(good, 2 * flags - 1, 0.)
    size = sf.rank(g.feature012.to_numpy()) - .5
    ret = sf.rank(g.feature013.to_numpy()) - .5
    turn = sf.rank(g.feature011.to_numpy()) - .5
    values = np.column_stack([signs, ret, turn])
    totals = np.column_stack([good, np.ones((len(g), 2))])
    order = np.arange(len(g))
    rng = np.random.default_rng(SEED + date)
    permutations = [order] + [
        sf.matched_permutation(sector, size, degree, False, rng) for _ in range(SHUFFLES)
    ]
    out = {"date_enc": date, "full_coverage": np.mean(degree > 0),
           "sectors": len(np.unique(sector)), "within_edges": matrix.nnz // 2}
    block = g[["date_enc", "sample_id"]].copy()
    # Baseline knows analyst coverage, size, industry and historical stock state.
    peer = group_sum(values, sector) - values
    n = group_sum(totals, sector) - totals
    strength = np.log1p(degree)
    block["degree"] = sf.rank(degree) - .5
    block["strength"] = strength
    block["industry"] = peer[:, 0] / np.maximum(n[:, 0], 1)
    block["ind_return"] = peer[:, 5] / np.maximum(n[:, 5], 1)
    block["size"] = size
    block["ret"] = ret
    block["turn"] = turn
    block["sign"] = signs[:, 0]
    block["hist"] = signs[:, 1:].mean(1)
    block["trend"] = np.mean(signs[:, :4] * signs[:, 1:], axis=1)
    for name, mapping in zip(LAYERS, permutations, strict=True):
        daily, stocks = layer(values, totals, sector, degree, matrix, mapping)
        out.update({f"{name}_{k}": value for k, value in daily.items()})
        block[[f"{name}_{k}" for k in STOCK]] = stocks.astype(np.float32)
    return out, block


def build(last=249):
    if last not in (249, 274):
        raise ValueError("Historical data only")
    CACHE.mkdir(exist_ok=True, parents=True)
    graph = pq.ParquetFile("Relation.parquet", read_dictionary=["relation"])
    for split in (("Train",) if last == 249 else ("Train", "Validation")):
        frame = pd.read_parquet(f"{split}.parquet", columns=FIELDS)
        frame = frame.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
        expected = np.arange(250) if split == "Train" else np.arange(250, 275)
        np.testing.assert_array_equal(frame.date_enc.unique(), expected)
        rows, days = [], []
        for date, g in frame.groupby("date_enc"):
            daily, stocks = snapshot(g, graph.read_row_group(int(date), use_threads=False), int(date))
            rows.append(stocks)
            days.append(daily)
            if date % 25 == 0:
                print("V15", split, date, flush=True)
        block = pd.concat(rows, ignore_index=True)
        table = pd.DataFrame(days).set_index("date_enc")
        if not np.isfinite(block.drop(columns="sample_id").to_numpy()).all() or not np.isfinite(table).all().all():
            raise ValueError("Non-finite graph feature")
        block.to_parquet(CACHE / f"{split}_nodes.parquet")
        table.to_parquet(CACHE / f"{split}_days.parquet")
        print(split, block.shape, table.shape, flush=True)


if __name__ == "__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        build(last=274)
