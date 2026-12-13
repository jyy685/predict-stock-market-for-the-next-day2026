"""Same-day V5 features and matched graph controls. Run from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

import two_tower as tt

CACHE = Path("outputs/market_v5")
RELATIONS = ("industry", "shareholder", "analyst")
SHORT = ("ind", "sh", "ana")
SEED = 20261214
CORE = ["chg_iqr", "turn_iqr", "liq_sd"]
BREADTH = [f"breadth{k}" for k in range(5)]
LEGACY = [*CORE, "chg_skew", "turn_skew", "up_big5", "dn_big5", "size_sd",
          "hl_sd", "open_iqr", "liq_iqr", *BREADTH, "breadth_decay",
          "breadth_mom", "streak_up5", "streak_dn5"]
DIRECTION = ["body", "fade", "repair", "overnight_proxy"]
PRESSURE = ["closing", "closing_hot", "closing_cold", "closing_size", "closing_sector"]
VOLUME = ["volume_body", "hot_repair", "hot_fade", "hot_tail", "turn_imbalance"]
SHAPE = ["tail_asymmetry", "flow_tail", "flow_body", "liquidity_iqr",
         "up_concentration", "size_split", "sector_spread"]
STATE = ["breadth", "mean5", "pulse", "continuation", "rebound", "persistence",
         "persistence_change", "signed_streak", "dispersion5"]
NETWORK = [f"{p}_{s}" for p in SHORT for s in ("lead", "lag", "core", "body_gap", "pressure_gap")]
OVERLAP = ["consensus", "reinforced", "shared_shock", "multi_gap", "multi_lag"]
NODE = ["sign", "hist", "open_sign", "close_extreme", "streak", "size_rank", "turn_rank", "ret_rank"]


def raw_panel(split):
    cols = ["date_enc", "Stk_enc", "sample_id", *tt.DAILY, *tt.LAGS]
    if split != "Test":
        cols.append("label")
    data = pd.read_parquet(f"{split}.parquet", columns=cols)
    if data.duplicated(["date_enc", "Stk_enc"]).any() or data.sample_id.duplicated().any():
        raise ValueError("Duplicate panel key")
    return data


def legacy_table(df):
    # Exact recipe of the saved Ridge100 experiment, including its z-score cutoffs.
    g = df.groupby("date_enc")
    result = pd.DataFrame(index=g.size().index)
    for key, col in [("chg", "feature013"), ("turn", "feature011"),
                     ("liq", "feature014"), ("open", "feature001")]:
        result[key + "_iqr"] = g[col].quantile(.75) - g[col].quantile(.25)
    result["liq_sd"] = g.feature014.std()
    result["chg_skew"] = g.feature013.skew()
    result["turn_skew"] = g.feature011.skew()
    result["size_sd"] = g.feature012.std()
    result["hl_sd"] = (df.feature002 - df.feature003).groupby(df.date_enc).std()
    result["up_big5"] = df.feature013.gt(.05).groupby(df.date_enc).mean()
    result["dn_big5"] = df.feature013.lt(-.05).groupby(df.date_enc).mean()
    for k, col in enumerate(tt.LAGS):
        result[BREADTH[k]] = df[col].eq(1).groupby(df.date_enc).mean()
    weights = .5 ** np.arange(5)
    result["breadth_decay"] = result[BREADTH] @ weights / weights.sum()
    result["breadth_mom"] = result.breadth0 - result[BREADTH[1:]].mean(axis=1)
    for key, value in [("streak_up5", 1), ("streak_dn5", 0)]:
        result[key] = df[tt.LAGS].eq(value).all(axis=1).groupby(df.date_enc).mean()
    return result[LEGACY]


def rank(values):
    return (rankdata(values) - .5) / len(values)


def average(values, mask):
    return float(values[mask].mean()) if mask.any() else 0.


def group_mean(x, labels):
    sums = np.bincount(labels, weights=x)
    return sums / np.maximum(np.bincount(labels), 1)


def prices(g, sector):
    o, h, l, turn, size, r, liq = g[tt.DAILY].to_numpy(float).T
    flags = g[tt.LAGS].to_numpy(float)
    observed = flags >= 0
    up = flags[:, 0] == 1
    down = flags[:, 0] == 0
    # O/C=1 is the modal non-imputed value. H/C and L/C reach 1 at opposite extrema.
    good = (o != 0) & (h != 0) & (l != 0)
    high = (h == h.min()) & good
    low = (l == l.max()) & good
    flat = high & low
    values, counts = np.unique(o[good], return_counts=True)
    mode = values[counts.argmax()]
    anchor = np.median(o[flat]) if flat.any() else mode
    reliable = counts.max() >= 5 and np.count_nonzero(counts == counts.max()) == 1
    if not reliable and not flat.any():
        good[:] = False
    body = np.where(good, np.sign(anchor - o), 0.)
    pressure = high.astype(float) - low.astype(float)
    tr, sr, rr, lr = map(rank, [turn, size, r, liq])
    hot = tr > .8
    fade = ((body < 0) & up).astype(float)
    repair = ((body > 0) & down).astype(float)
    signed = np.where(observed, 2 * flags - 1, 0.)
    rates = np.divide((flags == 1).sum(0), np.maximum(observed.sum(0), 1))
    cont, rebound = [], []
    for k in range(4):
        valid = observed[:, k] & observed[:, k + 1]
        cont.append(average(flags[:, k], valid & (flags[:, k + 1] == 1)))
        rebound.append(average(flags[:, k], valid & (flags[:, k + 1] == 0)))
    persistence = np.subtract(cont, rebound)
    valid = observed[:, 0]
    industry_n = np.bincount(sector)
    major = industry_n >= 10
    sector_up = np.bincount(sector, weights=up.astype(float))
    sec_totals = np.bincount(sector, weights=valid.astype(float))
    sec_rate = sector_up / np.maximum(sec_totals, 1)
    volume_sign = signed[:, 0]
    spread = (tr - .5) * body
    q10, q50, q90 = np.quantile(r, [.1, .5, .9])
    statistics = {
        "close_anchor_rows": int(flat.sum()), "matches": int((flat & (o == mode)).sum()),
        "use_mode": int(not flat.any()), "usable": int(good.sum()),
        "n": len(g), "body": average(body, good), "fade": average(fade, good & valid),
        "repair": average(repair, good & valid), "overnight_proxy": rates[0] - average((body > 0).astype(float), good),
        "closing": pressure.mean(), "closing_hot": average(pressure, hot),
        "closing_cold": average(pressure, tr < .2),
        "closing_size": average(pressure, sr > .8) - average(pressure, sr < .2),
        "closing_sector": group_mean(pressure, sector)[major].std(),
        "volume_body": spread.mean(), "hot_repair": average(repair, hot & valid & good),
        "hot_fade": average(fade, hot & valid & good),
        "hot_tail": average((rr > .9).astype(float) - (rr < .1).astype(float), hot),
        "turn_imbalance": average(tr, up) - average(tr, down),
        "tail_asymmetry": (q90 + q10 - 2 * q50) / max(q90 - q10, 1e-8),
        "flow_tail": np.quantile(liq, .95) - np.quantile(liq, .5),
        "flow_body": average(body, lr > .8) - average(body, lr < .2),
        "liquidity_iqr": np.ptp(np.quantile(liq, [.25, .75])),
        "up_concentration": np.abs(sector_up / max(sector_up.sum(), 1) - industry_n / len(g)).sum() / 2,
        "size_split": average(volume_sign, sr > .8) - average(volume_sign, sr < .2),
        "sector_spread": sec_rate[major].std(), "breadth": rates[0], "mean5": rates.mean(),
        "pulse": rates[0] - rates[1:].mean(), "continuation": np.mean(cont),
        "rebound": np.mean(rebound), "persistence": persistence.mean(),
        "persistence_change": persistence[0] - persistence[1:].mean(),
        "signed_streak": (flags == 1).all(axis=1).mean() - (flags == 0).all(axis=1).mean(),
        "dispersion5": rates.std(), "missing0": int((~valid).sum()),
    }
    node = np.column_stack([signed[:, 0], signed[:, 1:].mean(1), body, pressure,
                            signed.mean(1), sr - .5, tr - .5, rr - .5])
    return statistics, node, signed


def graph_matrices(file, date, g):
    edge = file.read_row_group(int(date))
    assert np.all(edge["date_enc"].to_numpy() == date)
    ids = pd.Index(g.Stk_enc)
    i, j = (ids.get_indexer(edge[col].to_numpy()) for col in ("Stk_enc1", "Stk_enc2"))
    rel = edge["relation"].combine_chunks()
    code = rel.indices.to_numpy()
    w = edge["weight"].to_numpy().astype(float)
    good = (i >= 0) & (j >= 0) & (i != j) & (w > 0)
    for key in RELATIONS:
        mask = good & (code == rel.dictionary.to_pylist().index(key))
        mat = csr_matrix((w[mask], (i[mask], j[mask])), shape=(len(g), len(g)))
        yield (mat + mat.T).tocsr()


def matched_permutation(sector, size, degree, is_industry, rng):
    # Relabel the graph within size/sector strata and small blocks of nearby degrees.
    # Industry cliques require sector-size matching across industries to alter edges.
    buckets = np.floor((size + .5) * 3).astype(int)
    strata = np.floor(rank(degree) * 4).astype(int) if is_industry else sector
    order = np.lexsort((rng.random(len(size)), degree, buckets, strata))
    keys = (strata * 3 + buckets)[order]
    group = np.cumsum(np.r_[True, np.diff(keys) != 0])
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(keys) != 0], np.arange(len(keys)), 0))
    block = group * len(keys) + (np.arange(len(keys)) - starts) // 8
    shuffled = np.lexsort((rng.random(len(keys)), block))
    mapping = np.empty(len(size), dtype=int)
    mapping[order] = order[shuffled]
    return mapping


def graph_features(mat, node, signs, sector, is_industry, rng):
    degree = np.diff(mat.indptr)
    height = rank(degree)
    core = (height > .8).astype(float)
    strength = mat @ np.ones(len(node))
    perm = matched_permutation(sector, node[:, 5], degree, is_industry, rng)
    # Use identical weights and node degrees up to relabeling. No edges cross dates.
    inverse = np.argsort(perm)
    x = np.column_stack([signs, node[:, 2:4], core * signs[:, 0], core])
    messages = mat @ np.column_stack([x, x[perm]])
    real, shuffled = np.split(messages, 2, axis=1)

    def summarize(m, norm, degree_rank):
        mean = m / np.maximum(norm[:, None], 1e-12)
        delta = mean[:, 0] - signs[:, 0]
        lead = np.mean(mean[:, 1:4] * signs[:, :3] - mean[:, :3] * signs[:, 1:4], axis=1)
        core_gap = (mean[:, 7] / np.maximum(mean[:, 8], .05) - signs[:, 0]) * (1 - degree_rank)
        result = np.column_stack([delta, lead, core_gap, mean[:, 5] - node[:, 2], mean[:, 6] - node[:, 3]])
        result[norm == 0] = 0.
        return result, mean[:, :5]

    real_features, history = summarize(real, strength, height)
    fake_features, _ = summarize(shuffled[inverse], strength[inverse], height[inverse])
    return real_features, fake_features, history, (perm != np.arange(len(perm))).mean()


def multigraph(messages):
    direction = np.column_stack([x[:, 0] for x in messages])
    agreement = np.all(direction > 0, axis=1).astype(float) - np.all(direction < 0, axis=1)
    # Up/down gaps across the three networks and their common component.
    consensus = np.sign(direction.mean(axis=1)) * np.min(np.abs(direction), axis=1)
    reinforced = agreement * np.abs(direction).mean(axis=1)
    shock = np.column_stack([x[:, 3] for x in messages]).mean(axis=1)
    return np.column_stack([*messages, consensus, reinforced, shock])


def build(test_only=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    graph = pq.ParquetFile("Relation.parquet", read_dictionary=["relation"])
    rows, dates = [], []
    for split in (("Test",) if test_only else ("Train", "Validation", "Test")):
        panel = raw_panel(split)
        legacy = legacy_table(panel)
        panel = panel.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
        # Preserve the original groupby precision and ordering of the three baseline variables.
        dispersion = tt.build_day_table(panel)[CORE]
        for date, g in panel.groupby("date_enc", sort=True):
            rng = np.random.default_rng(SEED + int(date))
            matrices = graph_matrices(graph, date, g)
            industry = next(matrices)
            sector = connected_components(industry, directed=False, return_labels=True)[1]
            summary, node, flags = prices(g, sector)
            true, placebo, history = [], [], []
            connections = None
            for j in range(3):
                matrix = industry if j == 0 else next(matrices)
                binary = matrix.astype(bool).astype(np.int8)
                connections = binary if connections is None else connections + binary
                actual, fake, lags, changed = graph_features(matrix, node, flags, sector, j == 0, rng)
                true.append(actual)
                placebo.append(fake)
                history.append(lags)
                summary[SHORT[j] + "_rewired"] = changed
            real, fake = multigraph(true), multigraph(placebo)
            # Separate actual overlapping edges from agreement across layers.
            overlap = (connections >= 2).astype(float)
            common, matched, _, changed = graph_features(overlap, node, flags, sector, False, rng)
            summary["multi_rewired"] = changed
            summary["overlap_coverage"] = float(np.mean(np.diff(overlap.indptr) > 0))
            real = np.column_stack([real, common[:, 0], common[:, 1]])
            fake = np.column_stack([fake, matched[:, 0], matched[:, 1]])
            for tag, features in [("network", real), ("random", fake)]:
                summary[tag + "_gap"] = np.std(features[:, -4])
                summary[tag + "_pressure"] = np.mean(features[:, -3] * np.abs(features[:, -4]))
                summary[tag + "_follow"] = np.mean(features[:, [1, 6, 11]])
            summary.update(legacy.loc[date].to_dict())
            for col in CORE:
                summary["base_" + col] = dispersion.loc[date, col]
            if split != "Test":
                y = g.label.to_numpy(float)
                summary["rate"] = y.mean()
                summary["stay"] = average(y, flags[:, 0] == 1)
                summary["bounce"] = average(y, flags[:, 0] == -1)
            dates.append(dict(date_enc=date, **summary))
            features = np.column_stack([node, flags, np.mean(history, axis=0), real, fake]).astype("float32")
            names = [*NODE, *[f"s{i}" for i in range(5)], *[f"n{i}" for i in range(5)],
                     *NETWORK, *OVERLAP, *["null_" + c for c in NETWORK + OVERLAP]]
            row = pd.DataFrame(features, columns=names)
            row["date_enc"] = date
            row["sample_id"] = g.sample_id.to_numpy()
            row["label"] = g.label.to_numpy(float) if split != "Test" else np.nan
            rows.append(row)
            if date % 25 == 0:
                print("snapshot", date, flush=True)
    table = pd.DataFrame(dates).set_index("date_enc")
    frame = pd.concat(rows, ignore_index=True)
    if test_only:
        assert np.array_equal(table.index, np.arange(275, 293))
        assert frame.sample_id.is_unique and len(frame) == 57138 and frame.label.isna().all()
        assert np.isfinite(table).all().all() and np.isfinite(frame[names]).all().all()
        return table, frame.drop(columns="label")
    assert np.array_equal(table.index, np.arange(293))
    assert frame.label.notna().equals(frame.date_enc < 275)
    assert np.isfinite(table.drop(columns=["rate", "stay", "bounce"])).all().all()
    assert np.isfinite(frame[names]).all().all()
    assert frame.sample_id.is_unique and len(frame) == 931977
    table.to_parquet(CACHE / "daily.parquet")
    frame.to_parquet(CACHE / "rows.parquet")
    print("features", table.shape, frame.shape, flush=True)


if __name__ == "__main__":
    build()
