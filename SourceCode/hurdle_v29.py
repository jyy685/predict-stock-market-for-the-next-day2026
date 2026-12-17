"""Fit separate proxy flat and conditional-move classifiers using Train only."""

from pathlib import Path

import features_v14 as ft
import grid_v19 as grid
import lightgbm as lgb
import model_v14 as price
import numpy as np
import pandas as pd
import stock_v12 as stock
from scipy.special import expit

KEYS = ft.KEYS
INPUTS = price.BANDS["nongraph"] + grid.TICK + grid.FLOW
OUT = Path("Results/V29")
CACHE = Path("outputs/v29")
LOG = Path("experiments/hurdle_v29.json")


def align(raw, node, quote):
    for df in (node, quote):
        for col in KEYS:
            np.testing.assert_array_equal(raw[col], df[col])
    if raw.duplicated(["Stk_enc", "date_enc"]).any():
        raise ValueError("Duplicate row")
    arr = pd.concat(
        [
            raw.reset_index(drop=True),
            node.drop(columns=KEYS).reset_index(drop=True),
            quote.drop(columns=KEYS).reset_index(drop=True),
        ],
        axis=1,
    )
    if not arr.columns.is_unique or not np.isfinite(arr[INPUTS].to_numpy()).all():
        raise ValueError("Invalid or repeated model features")
    return arr


def historical(split):
    if split not in ("Train", "Validation"):
        raise ValueError("Historical panels only")
    raw = pd.read_parquet(split + ".parquet", columns=KEYS + ["up_lag0", "label"]).sort_values(
        ["date_enc", "Stk_enc"]
    )
    node = pd.read_parquet(price.CACHE / (split + "_features.parquet"))
    quote = pd.read_parquet(grid.CACHE / (split + "_node.parquet"))
    raw = align(raw, node, quote)
    if not ((raw.date_enc <= 249).all() if split == "Train" else raw.date_enc.between(250, 274).all()):
        raise ValueError("Split mismatch")
    return raw


def targets(past, origin):
    if (
        origin > 275
        or past.date_enc.max() > min(249, origin - 2)
        or not past.date_enc.is_monotonic_increasing
    ):
        raise ValueError("An auxiliary response would be out of bounds")
    if (
        "label" not in past
        or not past.label.isin((0, 1)).all()
        or past.duplicated(["date_enc", "Stk_enc"]).any()
    ):
        raise ValueError("Invalid supervised history")
    future = past[["date_enc", "Stk_enc", "v_ret", "v_missing", "up_lag0"]].copy()
    future.date_enc = future.date_enc.astype(int) - 1
    future = future.rename(columns={"v_ret": "next_move", "v_missing": "absent", "up_lag0": "next_flag"})
    data = past.loc[past.date_enc < past.date_enc.max()].copy()
    data["regime"] = data.groupby("date_enc").label.transform("mean") > 0.5
    data = data.merge(future, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one", sort=False)
    same = data.label == data.next_flag
    good = same & (data.absent == 0) & np.isfinite(data.next_move)
    alt = ((data.next_move > 0) != data.label) & good
    proxy = (data.label == 0) & (data.next_move == 0) & good
    info = dict(
        origin=int(origin),
        last_raw=int(past.date_enc.max()),
        last_x=int(data.date_enc.max()),
        n=len(data),
        aligned=int(same.sum()),
        eligible=int(good.sum()),
        sign_mismatch=int(alt.sum()),
        flat=int(proxy.sum()),
        flat_rate=float(proxy.sum() / good.sum()) if good.any() else 0,
    )
    if good.mean() < 0.98:
        raise ValueError("Insufficient adjacent-date coverage")
    data = data.loc[good].drop(columns=["next_flag", "absent", "next_move"]).copy()
    data["flat"] = proxy.loc[good].to_numpy(dtype=int)
    return data, info


def fit_part(x, y, weights):
    clf = lgb.LGBMClassifier(**{**stock.SETTINGS, "n_jobs": 3})
    clf.fit(x, y, sample_weight=weights)
    return clf


def fit(past, origin):
    train, info = targets(past, origin)
    n = train.groupby("date_enc").flat.transform("size").to_numpy()
    w = 1 / n
    models = {"flat": fit_part(train[INPUTS], train.flat, w / w.mean())}
    for k, which in (("move", train.flat == 0), ("binary", train.flat >= 0)):
        for good in (False, True):
            t = train.loc[which & (train.regime == good)]
            models[(k, good)] = fit_part(t[INPUTS], t.label, stock.weights(t))
    return models, info


def hurdle(logit, p):
    if not ((p >= 0) & (p < 1)).all():
        raise ValueError("Invalid estimate")
    with np.errstate(divide="ignore"):
        return logit + np.log1p(-p) - np.logaddexp(0, logit + np.log(p))


def permutation(flat, obs, seed=2907):
    # Negative control. Keep size bins and the day's estimated flat probability distribution.
    rng = np.random.default_rng(seed)
    q = obs.groupby("date_enc").v_size.rank(method="average", pct=True).to_numpy()
    groups = 5 * (obs.date_enc.to_numpy(dtype=int) - int(obs.date_enc.min())) + np.minimum(
        (q * 5).astype(int), 4
    )
    idx = np.arange(len(flat))
    for g in np.unique(groups):
        at = np.flatnonzero(groups == g)
        idx[at] = rng.permutation(at)
    return flat[idx]


def apply(models, obs, base, origin, controls=True):
    if (
        set(obs.columns) != set(KEYS + ["up_lag0"] + INPUTS)
        or obs.date_enc.min() < origin
        or not obs.date_enc.is_monotonic_increasing
        or (origin == 275 and obs.date_enc.max() > 292)
        or (origin != 275 and obs.date_enc.max() > 274)
    ):
        raise ValueError("Bad predictors, dates or unexpected outcome column")
    if len(base) != len(obs) or not np.isfinite(base).all():
        raise ValueError("Invalid reference")
    ids = np.unique(obs.date_enc, return_inverse=True)[1]
    mean, r, sd = stock.center(base, ids)
    mu = mean[ids]
    high = expit(mu)
    prior = r / sd[ids]
    x = obs[INPUTS]
    p = models["flat"].predict_proba(x)[:, 1]

    def logit(key):
        lo = models[(key, False)].predict_proba(x, raw_score=True)
        hi = models[(key, True)].predict_proba(x, raw_score=True)
        return mu + (1 - high) * lo + high * hi

    def blend(u, w=0.25):
        final = mu + sd[ids] * stock.unit((1 - w) * prior + w * stock.unit(u, ids), ids)
        for old, new in zip((mean, sd), stock.center(final, ids)[::2], strict=True):
            np.testing.assert_allclose(old, new, atol=1e-10, rtol=0)
        return final

    direction = logit("move")
    full = hurdle(direction, p)
    scores = {"hurdle": blend(full)}
    if controls:
        scores.update(
            binary=blend(logit("binary")),
            move=blend(direction),
            penalty=blend(-p),
            shuffled=blend(hurdle(direction, permutation(p, obs))),
            standalone=blend(full, 1.0),
        )
    return scores, p
