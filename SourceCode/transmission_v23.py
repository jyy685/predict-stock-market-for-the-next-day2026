"""V23. Daily transmission forecasts, fixed-stock ablations, and paired historical evaluation."""
import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as review
import features_v23 as ft
import market_evaluation as ev


OUT = Path("Results/V23")
RECORD = Path("experiments/transmission_v23.json")
BASE = "V21"
PRIMARY = {k: dm.BLOCKS[k] for k in ("100", "150", "200", "frozen")}
ROLLING = ["100", "150", "200"]
OFFSETS = {f"offset_{k}": (k, k, k + 49) for k in (75, 125, 175, 225)}
DIAGNOSTICS = {**OFFSETS, "validation": dm.BLOCKS["validation"]}
EARLY = ("early", (50, 50, 274))
NULL = ft.TAGS[1:]
INDEPENDENT = ["independent_base", "independent_graph"]
METRICS = ["pooled", "daily", "sparse12", "sparse6", "sparse9", "cross", "large_gap_loss"]
SCALE = 4.
CAP = .20
REPS = 5000


def write(frame, name):
    dm.save_csv(frame, name + ".csv", OUT)


def features(table):
    ft.require_features(table)
    if not table.index.is_unique or not table.index.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered daily panel")
    controls = table[ft.CONTROLS].to_numpy(float)
    values = np.stack([table[ft.signal_columns(tag)].to_numpy(float) for tag in ft.TAGS], axis=0)
    if not np.isfinite(controls).all() or not np.isfinite(values).all():
        raise ValueError("Invalid observable values")
    real, counter = values[0], values[1:]
    centered = real - counter.mean(0)
    placebos = counter - (counter.sum(0) - counter) / (len(counter) - 1)
    data = {"joint": centered, "industry": centered[:, :3], "bridge": centered[:, 3:],
            "raw": real}
    data.update(zip(NULL, placebos, strict=True))
    return controls, data


def zscale(sc, x):
    return np.clip(sc.transform(x), -4., 4.)


@dataclass
class Fit:
    last: int
    control_scale: StandardScaler
    control_model: Ridge
    effects: dict


def fit(table, rate, shrink=2.):
    """Daily labels belong only to Train. The benchmark's predictions never enter this fit."""
    if table.index.max() > 249 or table.index.min() != 0 or len(table) < 40:
        raise ValueError("A Train prefix of at least 40 days is required")
    np.testing.assert_array_equal(table.index, np.arange(len(table)))
    np.testing.assert_array_equal(table.index, rate.index)
    if not rate.between(0, 1).all() or shrink <= 0:
        raise ValueError("Invalid target or regularization")
    n = len(table)
    raw, signals = features(table)
    sc = StandardScaler().fit(raw)
    x = zscale(sc, raw)
    basic = Ridge(alpha=float(n)).fit(x, rate.to_numpy(float))
    y = rate.to_numpy(float) - basic.predict(x)
    effects = {}
    for tag, values in signals.items():
        scaler = StandardScaler().fit(values)
        z = zscale(scaler, values)
        partial = Ridge(alpha=float(n)).fit(x, z)
        reg = Ridge(alpha=shrink*n).fit(z - partial.predict(x), y)
        effects[tag] = (scaler, partial, reg)
    return Fit(int(table.index.max()), sc, basic, effects)


def predict(model, table):
    """Return actual breadth estimates or market-score increments on a single snapshot or batch."""
    if table.index.min() < model.last + 2 or table.index.max() > 274:
        raise ValueError("Prediction date outside separated historical window")
    raw, signals = features(table)
    x = zscale(model.control_scale, raw)
    base = model.control_model.predict(x)
    result = pd.DataFrame(index=table.index)
    result["independent_base"] = np.clip(base, 0., 1.)
    for tag, (scale, partial, reg) in model.effects.items():
        partial_signal = zscale(scale, signals[tag]) - partial.predict(x)
        dy = reg.predict(partial_signal)
        if tag == "joint":
            result["independent_graph"] = np.clip(base + dy, 0., 1.)
        result[tag] = np.clip(SCALE * dy, -CAP, CAP)
    result["reverse"] = -result.joint
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid predictions")
    return result


def panel(validation):
    splits = ["Train", "Validation"] if validation else ["Train"]
    frame, data = [], []
    for split in splits:
        source = pd.read_parquet(f"{split}.parquet", columns=ft.KEYS + ["label"])
        source = source.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
        ids = pd.read_parquet(f"outputs/v14/{split}_features.parquet", columns=ft.KEYS)
        for k in ft.KEYS:
            np.testing.assert_array_equal(source[k], ids[k])
        frame.append(source[["date_enc", "label"]])
        data.append(pd.read_parquet(ft.CACHE / f"{split}_transmission.parquet"))
    frame = pd.concat(frame, ignore_index=True)
    table = pd.concat(data)
    np.testing.assert_array_equal(table.index, np.arange(275 if validation else 250))
    np.testing.assert_array_equal(table.rows, frame.groupby("date_enc").size())
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Incomplete truth")
    ft.require_features(table)
    return table, frame


def reference(period, truth, a, b):
    with np.load(f"outputs/v21/{period}.npz") as f:
        dates, y, score = f["date"], f["label"], f[BASE]
    this = truth[truth.date_enc.between(a, b)]
    np.testing.assert_array_equal(this.date_enc, dates)
    np.testing.assert_array_equal(this.label, y)
    if not np.isfinite(score).all() or len(score) != len(this):
        raise ValueError("Bad V21 benchmark")
    return dates, y, score


def forecast(table, truth, period, window):
    origin, a, b = window
    history = table.loc[:origin-2]
    train = truth.loc[truth.date_enc <= origin-2]
    rate = train.groupby("date_enc").label.mean()
    model = fit(history, rate)
    if model.last != origin-2 or model.last >= 250:
        raise ValueError("Unexpected model cutoff")
    block = table.loc[a:b]
    prediction = predict(model, block)
    dates, y, score = reference(period, truth, a, b)
    return prediction, dates, y, score, model


def candidates(prediction, dates, base):
    ids = prediction.index.get_indexer(dates)
    if (ids < 0).any():
        raise ValueError("Unknown evaluation day")
    mu = np.bincount(ids, weights=base) / np.bincount(ids)
    yield BASE, base
    yield "V21_market", mu[ids]
    for key in prediction:
        update = prediction[key].to_numpy()[ids]
        if key in INDEPENDENT:
            yield key, update
        else:
            adjusted = base + update
            np.testing.assert_allclose(adjusted - base, update, atol=1e-12, rtol=0.)
            yield key, adjusted


def baseline_check(period, metrics):
    src = pd.read_csv("Results/V21/folds.csv", dtype={"period": str})
    r = src.loc[(src.period == period) & (src.reference == "V12") & (src.model == BASE)]
    if len(r) != 1:
        raise ValueError("No unique V21 reference")
    np.testing.assert_allclose([metrics[k] for k in ("pooled", "daily", "sparse12")],
                               r[["auc", "daily_auc", "fixed12"]].to_numpy()[0], atol=1e-10, rtol=0.)


def paired(delta, den, counts, four=None):
    boot = ev.quadratic(counts, delta) / ev.quadratic(counts, den)
    omit = 1 - np.eye(len(den))
    leave = ev.quadratic(omit, delta) / ev.quadratic(omit, den)
    lo, hi = np.quantile(boot, [.025, .975])
    stats = dict(delta=delta.sum()/den.sum(), lo95=lo, hi95=hi,
                 loo_min=leave.min(), loo_max=leave.max())
    if four is not None:
        gain = ev.quadratic(four, delta) / ev.quadratic(four, den)
        stats.update(four_gain=gain.mean(), four_win=(gain>1e-12).mean())
    return stats, boot


def evaluate(period, window, table, truth):
    prediction, dates, y, base, model = forecast(table, truth, period, window)
    a, b = window[1:]
    idx = dates - a
    rate = np.bincount(idx, weights=y) / np.bincount(idx)
    rows, daily, matrices = [], [], {}
    masks = review.sparse_four() if b-a+1 == 50 else None
    for key, vector in candidates(prediction, dates, base):
        met, wins, den, level, auc = ev.block_metrics(y, dates, vector)
        if key == BASE:
            baseline_check(period, met)
            std = np.sqrt(np.bincount(idx, weights=(base-level[idx])**2) / np.bincount(idx))
            ref, day_auc, prior = met, auc, level
        if key in [*INDEPENDENT, "V21_market"]:
            np.testing.assert_allclose(auc, .5, rtol=0., atol=1e-12)
        else:
            np.testing.assert_allclose(auc, day_auc, rtol=0., atol=1e-12)
            np.testing.assert_allclose(vector - level[idx], base - prior[idx], rtol=0., atol=1e-11)
        matrices[key] = wins
        extra = {}
        if masks is not None:
            extra["four"] = (ev.quadratic(masks, wins)/ev.quadratic(masks, den)).mean()
        if key in INDEPENDENT:
            extra.update(breadth_mae=np.abs(level-rate).mean(), breadth_rmse=np.sqrt(np.mean((level-rate)**2)))
        rows.append(dict(period=period, model=key, fit_end=model.last, first=a, last=b,
                         **{k: met[k] for k in METRICS},
                         **{"delta_" + k: met[k]-ref[k] for k in METRICS},
                         day_rho=spearmanr(level, rate).statistic, **extra))
        if key not in NULL and key != "V21_market":
            daily.extend(dict(period=period, model=key, date_enc=t, mean=v, next_rate=r,
                              stock_sd=0. if key in INDEPENDENT else sd)
                         for t, v, r, sd in zip(range(a, b+1), level, rate, std, strict=True))
    matrices["placebo_mean"] = np.mean([matrices[k] for k in NULL], axis=0)
    stats, series = [], {}
    counts = dm.bootstrap_counts(b-a+1, ft.SEED + list({**PRIMARY, **DIAGNOSTICS}).index(period))
    for key, matrix in matrices.items():
        comparisons = [BASE]
        if key == "joint":
            comparisons.append("placebo_mean")
        if key == "independent_graph":
            comparisons.append("independent_base")
        for ref_key in comparisons:
            values, stream = paired(matrix-matrices[ref_key], den, counts, masks)
            stats.append(dict(period=period, model=key, reference=ref_key, **values))
            series[(key, ref_key)] = stream
    joint = matrices["joint"] - matrices[BASE]
    # For each date allocate half the cross-date gain and all within-date gain.
    attribution = pd.DataFrame(dict(period=period, date_enc=np.arange(a,b+1), rate=rate, prior=prior,
                                    update=prediction.joint.to_numpy(), final=prior+prediction.joint.to_numpy(),
                                    contribution=(joint.sum(0)+joint.sum(1))/(2*den.sum())))
    np.testing.assert_allclose(attribution.contribution.sum(), joint.sum()/den.sum(), atol=1e-12)
    weights = [dict(period=period, field=name, value=v) for name, v in
               zip(ft.signal_columns("real"), model.effects["joint"][2].coef_, strict=True)]
    return rows, daily, stats, series, attribution, weights


def aggregate(folds, names, streams):
    chosen = folds[folds.period.isin(names)]
    if set(chosen.period) != set(names):
        raise ValueError("Missing period")
    numbers = [*METRICS, "four", "day_rho", "breadth_mae", "breadth_rmse"]
    grouped = chosen.groupby("model", sort=False)
    avg = grouped[numbers].mean()
    for k in [*METRICS, "four"]:
        avg["delta_"+k] = avg[k] - avg.loc[BASE,k]
    avg["pooled_wins"] = grouped.delta_pooled.apply(lambda v: (v > 1e-12).sum())
    avg["sparse_wins"] = grouped.delta_sparse12.apply(lambda v: (v > 1e-12).sum())
    ci = []
    for key, ref in streams[names[0]]:
        series = np.mean([streams[name][(key,ref)] for name in names],axis=0)
        lo, hi = np.quantile(series, [.025, .975])
        ci.append(dict(model=key, reference=ref, lo95=lo, hi95=hi))
    return avg.reset_index(), pd.DataFrame(ci)


def matched(folds, summary, label):
    out = []
    groups = [(label, summary)] + list(folds.groupby("period", sort=False))
    for period, g in groups:
        v = g.set_index("model")
        for key in ["pooled","cross","sparse12","four"]:
            if not np.isfinite(v.loc["joint",key]):
                continue
            real, null = v.loc["joint",key], v.loc[NULL,key]
            out.append(dict(period=period, metric=key, actual=real, null_mean=null.mean(),
                            actual_minus_null=real-null.mean(), beats=int((real>null).sum()),
                            null_low=null.min(), null_high=null.max()))
    return pd.DataFrame(out)


def sample_dates(seed, days, n, reps=REPS):
    rng = np.random.default_rng(seed)
    compressed = days - 11*(n-1)
    selected = np.argpartition(rng.random((reps,compressed)), n-1, axis=1)[:, :n]
    draws = np.sort(selected, axis=1) + 11*np.arange(n)
    if np.diff(draws, axis=1).min() < 12 or draws.max() >= days:
        raise ValueError("Bad wide-spacing calendar")
    return draws


def subset_sum(matrix, draw):
    return matrix[draw[:,:,None], draw[:,None,:]].sum((1,2))


def wide(table, truth):
    period, window = EARLY
    pred, dates, y, base, model = forecast(table, truth, period, window)
    if model.last != 48:
        raise ValueError("Early model leaked a day")
    count = np.bincount(dates-50)
    bounds = np.r_[0, count.cumsum()]
    positives = np.add.reduceat(y, bounds[:-1])
    den = np.outer(positives, count-positives)
    calendars = {n: sample_dates(ft.SEED + n, horizon, n) for n, horizon in ((16,200),(18,225))}
    sums = {n: subset_sum(den,d) for n,d in calendars.items()}
    scores = {}
    for name, vector in candidates(pred, dates, base):
        wins = ev.compare_matrix(y, vector, bounds)
        scores[name] = {n: subset_sum(wins, draw) / sums[n] for n, draw in calendars.items()}
    scores["placebo_mean"] = {n: np.mean([scores[k][n] for k in NULL], axis=0) for n in calendars}
    rows = []
    for name, series in scores.items():
        refs = [BASE]
        if name == "joint":
            refs.append("placebo_mean")
        if name == "independent_graph":
            refs.append("independent_base")
        for ref in refs:
            for n, values in series.items():
                delta = values - scores[ref][n]
                lo, hi = np.quantile(delta, [.05, .95])
                rows.append(dict(model=name, reference=ref, days=n, horizon=200 if n==16 else 225,
                                 draws=len(delta), fit_end=48, auc=values.mean(), delta=delta.mean(),
                                 win=(delta>1e-12).mean(), q05=lo, q95=hi))
    return pd.DataFrame(rows)


def report(validation=False):
    table, truth = panel(validation)
    fields = ["rows", "valid", "leaders", "followers", "industries"] + [
        k for k in table if k.startswith(("industry_", "bridge_"))]
    desc = table.loc[:249,fields].agg(["min","mean","max"]).T.rename_axis("field")
    write(desc.reset_index(), "coverage")
    record = dict(seed=ft.SEED, permutations=ft.PERMUTATIONS, protocol="Results/V23/protocol.md",
                  candidate="joint", controls=ft.CONTROLS, real_signals=ft.signal_columns("real"),
                  ridge_scales=[1,2], multiplier=SCALE, cap=CAP,
                  validation=validation, repeats=REPS, windows={})
    for tag, schedule, groups in [("main", PRIMARY, ROLLING), ("diagnostic", DIAGNOSTICS, list(OFFSETS))]:
        if tag == "diagnostic" and not validation:
            continue
        rows, details, stats, effects, weights, streams = [], [], [], [], [], {}
        for key, window in schedule.items():
            results, daily, pairs, series, attrib, fitted = evaluate(key, window, table, truth)
            rows.extend(results)
            details.extend(daily)
            stats.extend(pairs)
            streams[key] = series
            effects.append(attrib)
            weights.extend(fitted)
            record["windows"][key] = dict(fit_end=window[0]-2, first=window[1], last=window[2])
            print("V23", key, {r["model"]:round(r["pooled"],6) for r in results
                              if r["model"] in [BASE, "joint", *INDEPENDENT]}, flush=True)
        folds = pd.DataFrame(rows)
        avg, ci = aggregate(folds, groups, streams)
        nulls = matched(folds, avg, "rolling" if tag=="main" else "offset")
        for file, values in [("folds", folds), ("summary", avg), ("ci",ci),
                             ("paired",pd.DataFrame(stats)), ("matched",nulls),
                             ("daily",pd.DataFrame(details)), ("attribution",pd.concat(effects)),
                             ("weights",pd.DataFrame(weights))]:
            write(values, tag+"_"+file)
        print(avg[~avg.model.isin(NULL)][["model","pooled","sparse12","four","daily","delta_pooled"]]
              .round(7).to_string(index=False), flush=True)
    if validation:
        print("V23 wide-spacing diagnostic", flush=True)
        early = wide(table, truth)
        write(early, "wide")
        record["windows"]["early"] = dict(fit_end=48, first=50, last=274)
    record["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__), Path(ft.__file__), OUT/"protocol.md")}
    dm.save_json(RECORD, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        report(validation=args.diagnostics)
