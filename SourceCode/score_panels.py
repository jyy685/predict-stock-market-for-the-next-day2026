"""Paired, embargoed forecasts for the score replay. Run from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import context_rank as cr
import joint_v8 as v8
import market_evaluation as ev
import market_models as mm
import market_v10 as ten
import market_v5 as v5
import regime_models as rm
import regime_v6 as v6
import snapshot_features as sf

CACHE = Path("outputs/score_v11")
OUT = Path("Results/V11")
REF = "V8-B"
OLD = ("V3", "V4", "V5 stable", "V5 aggressive", "V7-A", REF, "V8-A", "V9")
TEN = ("size_safe", "both_strata", "wick_width")
NEW = ("agree", "adaptive_width")
NAMES = OLD + TEN + NEW
FAMILIES = ("graph", "graph", "guard", "guard", "retrieval", "joint", "joint", "industry",
            "width", "width", "width", "width", "joint")
STATE = ("breadth0", "mean5", "dispersion5", "persistence", "base_chg_iqr",
         "base_turn_iqr", "size_split", "sector_spread")


def additions(adjust, day, base, dates):
    """Two fixed hypotheses. Both preserve the stock order within each snapshot."""
    shifts = adjust[list(TEN)].copy()
    shifts["agree"] = np.median(np.stack([adjust.size_safe, adjust.wick_width,
                                          np.zeros(len(adjust))]), axis=0)
    scores = {name: base + dates.map(shifts[name]).to_numpy() for name in shifts}
    level = pd.Series(np.asarray(base)).groupby(dates.to_numpy()).transform("mean").to_numpy()
    # Let individual ranks influence more cross-day pairs when persistence is weak.
    scale = 1.5 - np.tanh(np.abs(day.persistence) / .05)
    scores["adaptive_width"] = level + dates.map(scale).to_numpy() * (base - level)
    return scores


def compact(block, predictions):
    dates = block.date_enc.to_numpy()
    days, n = np.unique(dates, return_counts=True)
    y = block.label.to_numpy()
    if not np.array_equal(np.repeat(days, n), dates) or not np.isin(y, [0., 1.]).all():
        raise ValueError("Expected ordered, labeled historical rows")
    bounds = np.r_[0, n.cumsum()]
    pos = np.add.reduceat(y, bounds[:-1]).astype(float)
    pairs = np.outer(pos, n - pos)
    wins = []
    for name, score in predictions.items():
        if not np.isfinite(score).all():
            raise ValueError(name)
        w = ev.compare_matrix(y, score, bounds)
        np.testing.assert_allclose(w.sum()/pairs.sum(), roc_auc_score(y, score), atol=1e-12, rtol=0)
        wins.append(w)
    return dict(days=days, names=np.array(list(predictions)), wins=np.stack(wins), pairs=pairs)


def historical(day, rows, local, extra, dist, start, end):
    print("Date range", start, end, flush=True)
    frame = ten.read_frame(start)
    ids = frame.date_enc.between(start, end)
    frame = frame[ids].copy()
    dates = frame.date_enc
    available = extra.loc[start:end].drop(columns=rm.OUTCOMES)
    shifts = ten.adjustments(extra.loc[:start-2], available)
    scores = dict(zip((OLD[2], OLD[3], REF, "V9"), (frame[k].to_numpy() for k in ten.CONTROLS)))
    scores.update(additions(shifts, available, scores[REF], dates))
    if start != 50:
        block = rows[rows.date_enc.between(start, end)]
        np.testing.assert_array_equal(frame.sample_id, block.sample_id)
        np.testing.assert_array_equal(frame.label, block.label)
        rank = v5.aligned_rank(start, block)
        norms = mm.normal_scores(available, {k: np.sort(day.loc[:start-2, k]) for k in mm.BASE})
        ctrl = {"day_only": norms.mean(axis=1)[dates.to_numpy()-start]}
        v5.controls(day, block, start, rank, ctrl)
        scores["V3"], scores["V4"] = ctrl["v3"], ctrl["v4"]
        model = rm.DistributionModel().fit(dist.loc[:start-2])
        levels = model.predict(dist.loc[start:end].drop(columns="rate"))["width_retrieval"]
        scores["V7-A"] = levels[dates.to_numpy()-start] + .05 * rank
        pred, _ = cr.run(*v8.inputs(day, rows, local, start, end), tags=(v8.PRIMARY,))
        scores["V8-A"] = pred[v8.PRIMARY]
    return compact(frame, {k: scores[k] for k in NAMES if k in scores})


def build():
    CACHE.mkdir(exist_ok=True, parents=True)
    required = [ten.CACHE / f"baseline_{k}.parquet" for k in ten.roots.ORIGINS]
    if not all(p.exists() for p in required):
        ten.roots.build()
    if not (v6.df.CACHE / "features.parquet").exists():
        v6.df.build()
    if not (v5.gp.OUT / "daily.csv").exists():
        v5.gp.cache_graph()
    if not all(Path(f"outputs/graph_v4/dynamic{k}.npy").exists() for k in v6.FOLD_END):
        import dynamic_graph_v4 as v4
        graph = v4.load()
        v4.sample(graph)
        v4.train(graph)
        del graph
    day, rows, local = v8.load()
    extra, _ = ten.features()
    dist = pd.read_parquet(v6.df.CACHE / "features.parquet").loc[:274].join(day["rate"])
    for start, end in ten.roots.ORIGINS.items():
        result = historical(day, rows, local, extra, dist, start, end)
        np.savez_compressed(CACHE / f"{start}.npz", **result)
        print(start, "saved", result["wins"].shape, flush=True)


def read(start, a=None, b=None):
    with np.load(CACHE / f"{start}.npz") as f:
        dates, names = f["days"], tuple(f["names"].tolist())
        mask = (dates >= (start if a is None else a)) & (dates <= (dates[-1] if b is None else b))
        w, p = f["wins"][:, mask][:, :, mask], f["pairs"][mask][:, mask]
    if not mask.any() or names != (NAMES if start != 50 else tuple(k for k in NAMES if k not in
                                                               ("V3", "V4", "V7-A", "V8-A"))):
        raise ValueError("Missing historical scores. Rebuild panels.")
    return dates[mask], names, w, p


def summary():
    checks = {}
    for key, a, b in v5.FOLDS:
        start = 100 if key == "frozen" else a
        d, _, w, p = read(start, a, b)
        mask = np.arange(len(d)) % 12 == np.arange(12)[:, None]
        mask = mask.astype(float)
        checks[key] = (w.sum((1,2)) / p.sum(), np.stack(
            [ev.quadratic(mask, x) / ev.quadratic(mask, p) for x in w]).mean(1))
    rolling = np.stack([checks[str(k)] for k in ev.ORIGINS])
    table = pd.DataFrame({"rolling": rolling[:,0].mean(0), "sparse": rolling[:,1].mean(0),
                          "worst_sparse": rolling[:,1].min(0), "frozen": checks["frozen"][1],
                          "val_pooled": checks["250"][0]}, index=NAMES)
    for path, names in [("scored_models", OLD), ("metrics", TEN)]:
        archived = pd.read_csv(ten.OUTPUT / f"{path}.csv", index_col=0)
        np.testing.assert_allclose(table.loc[list(names)], archived.loc[list(names), table.columns],
                                   atol=1e-8, rtol=0)
    return table


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        build()
        print(summary().round(6))
