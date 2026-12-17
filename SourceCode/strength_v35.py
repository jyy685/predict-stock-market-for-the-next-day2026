"""Limit implicit directional exposure in one of the two within-day scores."""

from pathlib import Path

import legacy_v31 as old
import numpy as np
import stock_v12 as stock
import tilt_v21 as tilt
from scipy.special import expit

OUT = Path("Results/V35")
CACHE = Path("outputs/v35")
LOG = Path("experiments/strength_v35.json")


def strength(mu):
    return np.abs(2 * expit(np.asarray(mu, float)) - 1)


def candidate(mu):
    return 0.75 - 0.50 * strength(mu)


def core(legacy, plain, ids, weight):
    if (
        len(legacy) != len(plain)
        or len(ids) != len(legacy)
        or not np.isfinite(legacy).all()
        or not np.isfinite(plain).all()
    ):
        raise ValueError("Invalid old and new score vectors")
    mu, r, sd = stock.center(legacy, ids)
    if (
        (sd <= 1e-9).any()
        or np.shape(weight) != mu.shape
        or not np.isfinite(weight).all()
        or np.any((weight < 0) | (weight > 1))
    ):
        raise ValueError("Invalid reference or mixing weights")
    z = r / sd[ids]
    v = stock.unit(plain, ids)
    alpha = weight[ids]
    c = stock.unit((1 - alpha) * z + alpha * v, ids)
    final = mu[ids] + c * sd[ids]
    for a, b in zip((mu, sd), stock.center(final, ids)[::2], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    return final


def apply(legacy, plain, ids, fit, obs, context):
    # Only the preselected weight can be used at prediction time.
    np.testing.assert_array_equal(ids, np.unique(obs.date_enc, return_inverse=True)[1])
    w = candidate(stock.center(legacy, ids)[0])
    return tilt.apply(fit, obs, context, core(legacy, plain, ids, w))


def panel(raw, day, key, period):
    k, a, b = period
    with np.load(old.CACHE / (key + ".npz")) as f:
        d, y, legacy, plain, ref, check = [
            f[name] for name in ("date", "label", "legacy", "new_plain", "V21", "legacy25")
        ]
    u = raw.loc[raw.date_enc <= k - 2]
    v = raw.loc[raw.date_enc.between(a, b)]
    np.testing.assert_array_equal(d, v.date_enc)
    np.testing.assert_array_equal(np.arange(a, b + 1), np.unique(d))
    fit = tilt.build_fit(u, day.loc[: k - 2])
    context = day.loc[a:b]
    ids = d - a
    mu = stock.center(legacy, ids)[0]
    c = strength(mu)

    def control(q):
        tmp = core(legacy, plain, ids, q)
        return tilt.apply(fit, v, context, tmp)

    const = np.ones_like(mu)
    evaluated = dict(
        V21=ref,
        limit=apply(legacy, plain, ids, fit, v, context),
        inverse=control(0.25 + 0.5 * c),
        neutral_more=control(0.75 - 0.25 * c),
        strong_less=control(0.5 - 0.25 * c),
        low=control(0.25 * const),
        high=control(0.75 * const),
    )
    for phase in range(1, 4):
        evaluated["shift" + str(phase)] = control(np.roll(candidate(mu), len(mu) * phase // 4))
    replay = control(0.5 * const)
    np.testing.assert_allclose(replay, ref, rtol=0, atol=1e-10)
    np.testing.assert_allclose(evaluated["high"], check, rtol=0, atol=1e-10)
    return d, y, legacy, evaluated, np.max(np.abs(replay - ref))
