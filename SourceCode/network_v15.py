"""V15. Independent graph and matched comparisons on Train, plus a locked validation report."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as audit
import links_v15 as links
import market_evaluation as ev
import stock_v12 as sk
import width_v13 as prior

OUT = Path("Results/V15")
REC = Path("experiments/network_v15.json")
TRAIN = ["100", "150", "200"]
LABELS = {"label", "rate", "positives", "stay", "bounce"}
COLS = ["pooled", "daily", "sparse12", "cross", "sparse6", "sparse9", "large_gap_loss"]
BASE = "V12"
OBS = [*dm.CORE, "breadth", "mean5", "persistence", "breadth_decay"]
NO_LINK = "independent_no_edge"
CORE = "independent_analyst"
REAL = "analyst"


def data(validation):
    end = 274 if validation else 249
    splits = ["Train"] + (["Validation"] if validation else [])
    nodes = pd.concat([pd.read_parquet(links.CACHE / f"{part}_nodes.parquet")
                       for part in splits], ignore_index=True)
    market = pd.concat([pd.read_parquet(links.CACHE / f"{part}_days.parquet") for part in splits])
    if LABELS.intersection(nodes) or LABELS.intersection(market):
        raise ValueError("Labels present in cached features")
    day = dm.table(validation).join(market, validate="1:1")
    col = pd.read_parquet(dm.CACHE / "daily.parquet", columns=["breadth_decay"],
                          filters=[("date_enc", "<=", end)])
    day = day.join(col, validate="1:1")
    truth = pd.concat([pd.read_parquet(f"{part}.parquet",
                                        columns=["Stk_enc", "date_enc", "label", "sample_id"])
                        for part in splits], ignore_index=True)
    truth = truth.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    for k in ["date_enc", "sample_id"]:
        np.testing.assert_array_equal(truth[k], nodes[k])
    nodes["label"] = truth.label.to_numpy(float)
    np.testing.assert_array_equal(nodes.groupby("date_enc").label.mean(), day.rate)
    np.testing.assert_array_equal(day.index, np.arange(end + 1))
    if not np.isfinite(day.to_numpy()).all() or nodes.sample_id.duplicated().any():
        raise ValueError("Bad day array or duplicate ID")
    return nodes, day


def observable(frame):
    if LABELS.intersection(frame):
        raise ValueError("Outcomes forbidden in prediction inputs")


def guard(past, active, origin):
    if origin not in (100, 150, 200, 250):
        raise ValueError("Historical origins only")
    if (past.index.min() != 0 or past.index.max() != min(origin - 2, 249)
            or active.index.min() < origin or active.index.max() > 274
            or not past.index.is_unique or not active.index.is_unique):
        raise ValueError("Bad training or evaluation dates")
    observable(active)


def prior_level(reference, block):
    """Independent of all previous predictions. Use raw daily ranks and observable trend."""
    observable(reference)
    observable(block)
    dispersion = np.mean([dm.empirical(block[k], reference[k]) for k in dm.CORE], axis=0)
    trend = np.tanh(np.maximum(block.persistence.to_numpy(), 0.) / .05)
    direction = dm.empirical(block.breadth_decay, reference.breadth_decay)
    return dispersion + .25 * trend * direction, trend


def market_design(day, name):
    observable(day)
    wave = day[name + "_wave"].to_numpy()
    breadth = day.breadth.to_numpy() - .5
    flux = day[name + "_flux"].to_numpy()
    fields = ["core_gap", "core_ret", "core_turn", "pressure"]
    return np.column_stack([day[[name + "_" + k for k in fields]], wave * breadth, flux * breadth,
                            day[name + "_excess"] * breadth, day[name + "_coherence"] * breadth])


def level_delta(past, obs, name, origin):
    guard(past, obs, origin)
    raw = past.drop(columns=list(LABELS.intersection(past)))
    train, forecast = market_design(raw, name), market_design(obs, name)
    base_train, _ = prior_level(raw[OBS], raw[OBS])
    _, trend = prior_level(raw[OBS], obs[OBS])
    sc = StandardScaler().fit(train)
    # Fixed scale translates a probability-point residual to the score dimension.
    residual = (past.rate.to_numpy() - .5) / .15 - base_train
    reg = Ridge(alpha=4 * len(train), fit_intercept=False).fit(sc.transform(train), residual)
    correction = reg.predict(np.clip(sc.transform(forecast), -3., 3.))
    return np.clip(correction, -.35, .35) * (1. - .5 * trend)


def own_design(nodes, m, trend):
    observable(nodes)
    names = ["ret", "turn", "size", "sign", "hist", "degree", "strength",
             "industry", "ind_return", "trend"]
    u = nodes[names].to_numpy(np.float32)
    r, t, size, s, hist, d, strength, ind, ir, streak = u.T
    return np.column_stack([u, np.abs(r), r ** 2, r * t, s * t, r * size, np.abs(hist),
                            (r - ir) * t, d * ind, d * r, s * streak, hist * t, size * t,
                            (r > .48), (r < -.48), np.maximum(r - .40, 0),
                            u * np.tanh(m[:, None]), u * trend[:, None]]).astype(np.float32)


def edge_design(nodes, name, m, trend):
    observable(nodes)
    v = nodes[[name + "_" + k for k in links.STOCK]].to_numpy(np.float32)
    gap = v[:, 0]
    return np.column_stack([v, gap * nodes.sign, gap * nodes.turn, gap * nodes.degree, abs(gap),
                            gap * nodes.ret, v * np.tanh(m[:, None]), v * trend[:, None]]).astype(np.float32)


def fit_linear(train, obs, response, strength):
    # Predict within-date deviations. All feature and target scaling fitted to the prefix.
    scaler = StandardScaler().fit(train)
    x = np.clip(scaler.transform(train), -5., 5.)
    z = np.clip(scaler.transform(obs), -5., 5.)
    model = Ridge(alpha=strength * len(train), fit_intercept=False,
                  solver="cholesky").fit(x, response.astype(np.float32))
    return (x @ model.coef_).astype(float), (z @ model.coef_).astype(float)


def independent(train, test, past, active, origin):
    """Fit both the level and stock residual from raw observations, with zero saved scores."""
    guard(past, active, origin)
    observable(test)
    if train.date_enc.max() != past.index.max() or test.date_enc.min() != active.index.min():
        raise ValueError("Bad node window")
    itrain = past.index.get_indexer(train.date_enc)
    iobs = active.index.get_indexer(test.date_enc)
    if min(itrain.min(), iobs.min()) < 0:
        raise ValueError("Unmatched days")
    raw = past[OBS]
    m, trend = prior_level(raw, raw)
    mu, heat = prior_level(raw, active[OBS])
    x, z = (m[itrain], trend[itrain]), (mu[iobs], heat[iobs])
    p = past.rate.to_numpy()[itrain]
    # Give rare risers/fallers more leverage, with a bounded variance floor.
    y = (train.label.to_numpy(float) - p) / np.sqrt(np.maximum(p * (1. - p), .05))
    train = train.drop(columns="label")
    fitted, pred = fit_linear(own_design(train, *x), own_design(test, *z), y, .15)
    resid = y - sk.center(fitted, itrain)[1]
    no_edge = sk.unit(pred, iobs)
    out = {NO_LINK: mu[iobs] + .05 * no_edge}
    corrections = {}
    for name in links.LAYERS:
        delta = level_delta(past, active, name, origin)
        _, stock = fit_linear(edge_design(train, name, *x), edge_design(test, name, *z), resid, .75)
        combined = sk.unit(pred + stock, iobs)
        out["independent_" + name] = (mu + delta)[iobs] + .05 * combined
        corrections[name] = (delta, combined - no_edge)
        if name == REAL:
            out["independent_stock"] = mu[iobs] + .05 * combined
            out["independent_level"] = (mu + delta)[iobs] + .05 * no_edge
    return out, corrections


def augment(base, idx, independent_scores, corrections):
    out = {BASE: base, **independent_scores}
    mu, _, scale = sk.center(base, idx)
    stock = sk.unit(base, idx)
    for name, (delta, change) in corrections.items():
        tilted = sk.unit(stock + change, idx)
        width = scale[idx] * tilted
        out["joint_" + name] = (mu + delta)[idx] + width
        out["stock_" + name] = mu[idx] + width
        out["level_" + name] = base + delta[idx]
        np.testing.assert_allclose(sk.center(out["stock_" + name], idx)[0], mu, atol=1e-10)
        np.testing.assert_allclose(sk.center(out["stock_" + name], idx)[2], scale, atol=1e-10)
    return out


def v12(truth, a, b, origin, day):
    _, baseline, dates, y = prior.historical(origin, a, b, day)
    np.testing.assert_array_equal(truth.date_enc, dates)
    np.testing.assert_array_equal(truth.label, y)
    reference, _ = sk.reference(truth, origin)
    with np.load(audit.LOCAL / f"experts_{origin}.npz") as f:
        mask = (f["date"] >= a) & (f["date"] <= b)
        np.testing.assert_array_equal(f["base"][mask], reference)
    return baseline, dates, y


def metrics(block, scores, dates, y):
    rows, daily, matrices = [], [], {}
    for key, s in scores.items():
        m, wins, den, level, auc = ev.block_metrics(y, dates, s)
        if key == BASE:
            checks = pd.read_csv(dm.OUT / "gate_folds.csv")
            ref = checks.loc[(checks.period.astype(str) == block) & (checks.model == "market")]
            np.testing.assert_allclose([m[k] for k in COLS], ref.iloc[0][COLS].astype(float), atol=1e-10, rtol=0.)
            common = level
        mats = audit.sparse_four() if block in TRAIN else None
        extra = {}
        if mats is not None:
            extra = {"four": (ev.quadratic(mats, wins) / ev.quadratic(mats, den)).mean()}
        rows.append(dict(period=block, model=key, **{k: m[k] for k in COLS}, **extra,
                         level_rho=spearmanr(level, common).statistic))
        daily.extend(dict(period=block, model=key, date_enc=d, daily=u, level=v)
                     for d, u, v in zip(np.unique(dates), auc, level, strict=True))
        matrices[key] = wins
    return rows, daily, matrices, den


def stress(block, matrices, den):
    seed = links.SEED + list(dm.BLOCKS).index(block)
    draws = dm.bootstrap_counts(len(den), seed, reps=3000)
    subset = audit.sparse_four() if block in TRAIN else None
    loo = 1 - np.eye(len(den))
    result, series = [], {}
    for key, mat in matrices.items():
        against = [BASE]
        if key.startswith("independent_") and key != NO_LINK:
            against += [NO_LINK]
        if key.endswith("_analyst"):
            against += ["matched_mean"]
        for ref in against:
            counter = matrices[ref] if ref != "matched_mean" else np.mean(
                [matrices[key.replace("_analyst", "_" + tag)] for tag in links.LAYERS[1:]], axis=0)
            delta = mat - counter
            arr = ev.quadratic(draws, delta) / ev.quadratic(draws, den)
            omit = ev.quadratic(loo, delta) / ev.quadratic(loo, den)
            series[(key, ref)] = arr
            extra = {}
            if subset is not None:
                gains = ev.quadratic(subset, delta) / ev.quadratic(subset, den)
                extra = dict(four_gain=gains.mean(), four_win=np.mean(gains > 1e-12))
            lo, hi = np.quantile(arr, [.025, .975])
            result.append(dict(period=block, model=key, reference=ref, delta=delta.sum()/den.sum(),
                               lo95=lo, hi95=hi, loo_min=omit.min(), loo_max=omit.max(), **extra))
    return result, series


def run(validation):
    nodes, day = data(validation)
    rows, daily, checks, streams, logs = [], [], [], [], []
    for block, (origin, a, b) in dm.BLOCKS.items():
        if block == "validation" and not validation:
            continue
        print("fit", block, flush=True)
        past, train = day.loc[:origin - 2], nodes.loc[nodes.date_enc <= origin - 2]
        active = day.loc[a:b].drop(columns=list(LABELS.intersection(day)))
        truth = nodes.loc[nodes.date_enc.between(a, b)]
        raw, deltas = independent(train, truth.drop(columns="label"), past, active, origin)
        base, dates, y = v12(truth, a, b, origin, day)
        scores = augment(base, dates - a, raw, deltas)
        records, detail, mats, den = metrics(block, scores, dates, y)
        rows.extend(records)
        daily.extend(detail)
        report, boot = stress(block, mats, den)
        checks.extend(report)
        if block in TRAIN:
            streams.append(boot)
        logs.append(dict(period=block, fit_end=int(past.index.max()), fit_days=len(past),
                         fit_rows=len(train), first=a, last=b, rows=len(truth)))
        print(pd.DataFrame(records).query("model in ['V12','independent_no_edge','independent_analyst',"
                                          "'joint_analyst','stock_analyst','level_analyst']")
              [["model", "pooled", "daily", "sparse12"]].to_string(index=False), flush=True)
    folds = pd.DataFrame(rows)
    paired = pd.DataFrame(checks)
    ci = []
    for model, ref in streams[0]:
        delta = np.mean([entry[(model, ref)] for entry in streams], axis=0)
        lo, hi = np.quantile(delta, [.025, .975])
        m = paired[(paired.model == model) & (paired.reference == ref) & paired.period.isin(TRAIN)]
        ci.append(dict(model=model, reference=ref, delta=m.delta.mean(), lo95=lo, hi95=hi,
                       folds_up=int((m.delta > 1e-12).sum()), four_gain=m.four_gain.mean(),
                       four_win=m.four_win.mean()))
    summary = folds[folds.period.isin(TRAIN)].groupby("model", sort=False)[COLS + ["four"]].mean()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [("folds", folds), ("summary", summary.reset_index()), ("by_day", pd.DataFrame(daily)),
                        ("paired_folds", paired), ("paired", pd.DataFrame(ci))]:
        dm.save_csv(frame, name + ".csv", OUT)
    fields = ["full_coverage", "within_edges", "analyst_coverage", "analyst_excess", "analyst_wave"]
    fields += [f"{name}_moved" for name in links.LAYERS[1:]]
    desc = day.loc[:249, fields].agg(["mean", "min", "max"]).T
    dm.save_csv(desc.rename_axis("field").reset_index(), "coverage.csv", OUT)
    src = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
           [Path(__file__), Path(links.__file__)]}
    dm.save_json(REC, dict(seed=links.SEED, matched_shuffles=links.SHUFFLES, validation=validation,
                           windows=logs, models=summary.index.tolist(), source_sha256=src,
                           fixed=dict(level_ridge="4*n_days", stock_ridge="0.15*n_rows",
                                      edge_ridge="0.75*n_rows", sigma=.05, edge_prior=3),
                           primary="independent_analyst", baseline="V12 market",
                           output=OUT.as_posix()))
    print(summary[["pooled", "daily", "sparse12", "four"]].round(7).to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validation", action="store_true")
    args = p.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        run(args.validation)
