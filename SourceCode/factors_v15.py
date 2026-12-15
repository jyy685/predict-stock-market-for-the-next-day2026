"""V15-B. A signed network from past common movement, tested independently of analyst edges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import network_v15 as net
from network_v15 import dm, ev, links, sk

DIM = 8
REFERENCE = "V12"

def regime(train, daily, low=.75, high=.95):
    """Smoothly switch gain sign only in unusually persistent states."""
    net.observable(train)
    net.observable(daily)
    q1, q2 = np.quantile(train.persistence.to_numpy(), [low, high])
    return 2. * np.clip((daily.persistence.to_numpy() - q1) / max(q2-q1, 1e-8), 0., 1.) - 1.

def _basis(known):
    net.observable(known)
    grid = known.pivot(index="date_enc", columns="Stk_enc", values="ret")
    grid = grid.loc[:, grid.count() >= 40]
    x = grid.fillna(0.).to_numpy(dtype=float)
    x -= x.mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=0), 1e-8)
    _, _, right = np.linalg.svd(x, full_matrices=False)
    u = right[:16].T
    return grid.columns, u


def fit_loadings(known, origin):
    """Only unlabeled Train rows with at least 40 observations can have exposure."""
    net.observable(known)
    if known.date_enc.max() != origin - 2 or origin > 250:
        raise ValueError("Out-of-period network fit")
    columns, u = _basis(known)
    prof = known.groupby("Stk_enc")[["size", "degree"]].mean().loc[columns]
    # Exchange loadings only within historical joint size/degree quintiles.
    bin_id = np.floor(5 * (prof.to_numpy() + .5)).astype(int)
    strata = 5 * bin_id[:, 0] + bin_id[:, 1]
    rng = np.random.default_rng(links.SEED + origin)
    perms = []
    for _ in range(links.SHUFFLES):
        ids = np.arange(len(strata))
        for s in np.unique(strata):
            ix = np.flatnonzero(strata == s)
            ids[ix] = rng.permutation(ix)
        perms.append(ids)
    return columns, u, perms


def project(u, x):
    """Apply signed low-rank graph without dense materialization or self edges."""
    return u @ (u.T @ x) - (u * u).sum(1, keepdims=True) * x


def fit_tilt(train, persistence):
    """No I/O. Pass a complete Train prefix, optionally 0..249, and a date-indexed Series."""
    net.observable(train)
    stop = int(train.date_enc.max())
    if not (39 <= stop <= 249) or not persistence.index.is_unique:
        raise ValueError("Train prefix or persistence index is invalid")
    np.testing.assert_array_equal(np.unique(train.date_enc), np.arange(stop + 1))
    known = train[["date_enc", "Stk_enc"]].copy()
    g = train.groupby("date_enc").feature013
    known["ret"] = (g.rank(method="average") - .5) / g.transform("size") - .5
    levels = persistence.loc[np.arange(stop+1)].to_frame(name="persistence")
    if not np.isfinite(levels.to_numpy()).all():
        raise ValueError("Historical persistence missing")
    columns, u = _basis(known)
    return stop, columns, u[:, :DIM], levels


def apply_tilt(fit, obs, persistence, baseline):
    """No I/O. Score complete independent snapshots in any row order, preserving mean and SD."""
    net.observable(obs)
    stop, columns, loadings, history = fit
    scores_in = np.asarray(baseline, float)
    if (scores_in.shape != (len(obs),) or not np.isfinite(scores_in).all()
            or obs.duplicated(["date_enc", "Stk_enc"]).any()
            or obs.date_enc.min() < stop + 2 or not persistence.index.is_unique):
        raise ValueError("Missing, duplicated or out-of-period forecast")
    keys = obs.Stk_enc.to_numpy()
    flags = obs[links.FLAGS].to_numpy(float)
    signed = np.where(flags >= 0, 2 * flags - 1, 0.)
    dates = np.unique(obs.date_enc)
    state = persistence.loc[dates].to_frame(name="persistence")
    if not np.isfinite(state.to_numpy()).all():
        raise ValueError("Current persistence missing")
    gate = regime(history, state)
    out = scores_in.copy()
    for weight, idx in zip(gate, obs.groupby("date_enc", sort=True).indices.values(), strict=True):
        pos = columns.get_indexer(keys[idx])
        u = loadings[pos]
        u[pos < 0] = 0.
        _, tilt = message(u, signed[idx])
        base = scores_in[idx]
        mu, sd = base.mean(), base.std()
        if sd <= 1e-12:
            continue
        shifted = (base - mu) / sd + .2 * weight * tilt
        if shifted.std() > 1e-12:
            out[idx] = mu + sd * (shifted - shifted.mean()) / shifted.std()
    return out


def message(u, signed):
    valid = signed != 0.
    mean = signed.sum(0) / np.maximum(valid.sum(0), 1)
    x = (signed - mean) * valid
    z = project(u, x)
    # Fraction of each lag's dispersion explained by current neighbor responses.
    strength = np.sum(x[:, 1:] * z[:, :4], axis=0) / np.maximum(np.sum(x[:, 1:] ** 2, axis=0), 1.)
    inter = np.mean(strength)
    # A separate stock adjustment requires corroboration over all four transitions.
    slope = np.sum(x[:, :4] * z[:, 1:]) / (np.sum(z[:, 1:] ** 2) + .04 * x[:, 1:].size)
    v = z[:, 0]
    return inter, np.tanh(slope / .2) * (v - v.mean()) / max(v.std(), .05)


def signals(obs, columns, u, perms):
    net.observable(obs)
    ids = columns.get_indexer(obs.Stk_enc)
    # A previously unseen firm has no graph exposure and cannot contribute a message.
    unseen = ids < 0
    signed = obs[links.FLAGS].to_numpy(float)
    signed = np.where(signed >= 0, 2 * signed - 1, 0.)
    bundle = {"real": u[:, :DIM], "rank4": u[:, :4], "rank16": u[:, :16]}
    for i, p in enumerate(perms):
        bundle[f"null{i}"] = u[p, :DIM]
    out = {}
    for name, values in bundle.items():
        matrix = values[ids]
        matrix[unseen] = 0.
        pairs = [message(matrix[idx], signed[idx]) for idx in obs.groupby("date_enc").indices.values()]
        out[name] = (np.array([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
    return out, np.mean(~unseen)


def scores(baseline, ids, raw, daily, train):
    mu, _, sd = sk.center(baseline, ids)
    z = sk.unit(baseline, ids)
    width = dm.empirical(daily.breadth_decay, train.breadth_decay)
    gate = regime(train, daily)
    out = {REFERENCE: baseline}
    for tag, (peer, tilt) in raw.items():
        # Positive lag persistence of common modes implies a continuation signal.
        delta = .15 * np.tanh(peer / .04) * width
        stock = sk.unit(z + .2 * tilt, ids)
        out["factor_" + tag] = (mu + delta)[ids] + sd[ids] * stock
        out["gated_" + tag] = baseline + (gate * delta)[ids]
        out["reversed_" + tag] = baseline - delta[ids]
        # Subsequent ablation. Preserve both daily location and width exactly.
        shifted = sk.unit(z + .2 * gate[ids] * tilt, ids)
        out["tilt_" + tag] = mu[ids] + sd[ids] * shifted
        # Only an unusually high persistence can override reversal.
        threshold = train.persistence.mean() + 2. * train.persistence.std()
        rare = np.where(daily.persistence.to_numpy() > threshold, 1., -1.)
        out["rare_" + tag] = (mu + rare * delta)[ids] + sd[ids] * shifted
        if tag == "real":
            out["factor_stock"] = mu[ids] + sd[ids] * stock
            out["factor_level"] = baseline + delta[ids]
            out["gated_early"] = baseline + (regime(train, daily, .60, .90) * delta)[ids]
            out["gated_late"] = baseline + (regime(train, daily, .80, .98) * delta)[ids]
            out["gated_joint"] = (mu + gate * delta)[ids] + sd[ids] * shifted
            out["gated_half"] = baseline + (.5 * gate * delta)[ids]
            for multiplier in (.10, .30):
                adjusted = sk.unit(z + multiplier * gate[ids] * tilt, ids)
                out[f"tilt_{int(multiplier*100)}"] = mu[ids] + sd[ids] * adjusted
            np.testing.assert_allclose(sk.center(out["tilt_real"], ids)[0], mu, atol=1e-10)
            np.testing.assert_allclose(sk.center(out["tilt_real"], ids)[2], sd, atol=1e-10)
    return out


def run(validation=False):
    nodes, day = net.data(validation)
    splits = ["Train", "Validation"] if validation else ["Train"]
    df = pd.concat([pd.read_parquet(f"{s}.parquet", columns=["date_enc", "Stk_enc", "sample_id", *links.FLAGS])
                    for s in splits], ignore_index=True)
    df = df.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    np.testing.assert_array_equal(df.sample_id, nodes.sample_id)
    known = nodes[["date_enc", "ret", "size", "degree"]].assign(Stk_enc=df.Stk_enc)
    rows, paired, summaries, logs, daily = [], [], [], [], []
    for period, (origin, a, b) in dm.BLOCKS.items():
        if period == "validation" and not validation:
            continue
        origin_data = known[known.date_enc <= origin - 2]
        cols, weights, perms = fit_loadings(origin_data, origin)
        obs = df[df.date_enc.between(a, b)]
        signal, coverage = signals(obs, cols, weights, perms)
        baseline, dates, y = net.v12(nodes.loc[obs.index], a, b, origin, day)
        out = scores(baseline, dates - a, signal, day.loc[a:b, net.OBS], day.loc[:origin-2, net.OBS])
        records, detail, matrices, den = net.metrics(period, out, dates, y)
        auc = pd.DataFrame(detail).pivot(index="date_enc", columns="model", values="daily")
        state = regime(day.loc[:origin-2, net.OBS], day.loc[a:b, net.OBS])
        for t, s, m in zip(range(a, b+1), state, signal["real"][0], strict=True):
            daily.append(dict(period=period, date_enc=t, gate=s, persistence=day.persistence.loc[t], peer=m,
                              tilt_daily_delta=auc.loc[t,"tilt_real"]-auc.loc[t,REFERENCE],
                              tilt_vs_null=auc.loc[t,"tilt_real"]-auc.filter(like="tilt_null").loc[t].mean()))
        rows.extend(records)
        # Compare against the mean of the four independently evaluated controls.
        for family in ["factor", "gated", "reversed", "tilt", "rare"]:
            matrices[family+"_matched_mean"] = np.mean(
                [matrices[f"{family}_null{i}"] for i in range(links.SHUFFLES)], axis=0)
        report, boot = net.stress(period, matrices, den)
        paired.extend(report)
        if period in net.TRAIN:
            summaries.append(boot)
        logs.append(dict(period=period, fit_end=origin-2, known_firms=len(cols), coverage=coverage,
                         moved=np.mean([np.mean(p != np.arange(len(p))) for p in perms])))
        print(period, "coverage", round(coverage, 5), flush=True)
    frame = pd.DataFrame(rows)
    compare = pd.DataFrame(paired)
    train = frame[frame.period.isin(net.TRAIN)].groupby("model", sort=False)[net.COLS + ["four"]].mean()
    for col in train.index:
        d = np.mean([s[(col, REFERENCE)] for s in summaries], axis=0)
        train.loc[col, ["lo95", "hi95"]] = np.quantile(d, [.025, .975])
    for family in ["factor", "gated", "reversed", "tilt", "rare"]:
        diff = np.mean([s[(family+"_real", REFERENCE)] - s[(family+"_matched_mean", REFERENCE)]
                        for s in summaries], axis=0)
        low, high = np.quantile(diff, [.025, .975])
        train.loc[family+"_real", ["vs_matched_lo95", "vs_matched_hi95"]] = [low, high]
    for file, data in [("folds", frame), ("summary", train.reset_index()),
                       ("paired_folds", compare), ("coverage", pd.DataFrame(logs)),
                       ("states", pd.DataFrame(daily))]:
        dm.save_csv(data, "factor_" + file + ".csv", net.OUT)
    record = json.loads(net.REC.read_text(encoding="utf-8"))
    record["factors"] = dict(validation=validation, primary="factor_real", dimensions=DIM,
                             support=40, shuffles=links.SHUFFLES, seed=links.SEED,
                             exploratory=["gated", "tilt", "rare"], models=train.index.tolist(),
                             rolling_vs_V12=train[["pooled", "daily", "sparse12"]]
                             .subtract(train.loc[REFERENCE]).dropna(axis=1).to_dict("index"))
    record["source_sha256"][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dm.save_json(net.REC, record)
    print(train[["pooled", "daily", "sparse12", "four", "lo95", "hi95"]].to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validation", action="store_true")
    args = p.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        run(args.validation)
