"""V10 daily adjustments. No label from the target period, no target-period ranks."""
import numpy as np
import pandas as pd
from scipy.special import logit, ndtr, ndtri
from sklearn.linear_model import Ridge

import candle_range as candle
from market_models import BASE, normal_scores
from regime_models import OUTCOMES

FEATURES = {"location": candle.LEVEL, "wick": candle.REJECTION, "range": candle.SHAPE,
            "flow": candle.FLOW, "all": candle.LEVEL + candle.REJECTION + candle.SHAPE + candle.FLOW}
TAIL = ("smooth_return", "smooth_turn", "smooth_both", "tail_return", "tail_turn",
        "tail_both", "soft_outliers", "robust_vote", "liquidity_ties")
CANDLES = tuple("candle_" + k for k in FEATURES) + ("consistent", "residual", "split_vote")
COMBOS = ("range_smooth", "flow_tail", "consistent_smooth")
NAMES = (*CANDLES, *TAIL, *COMBOS)


def tail_scores(train, x, old):
    # Gaussian smoothing of the *training* empirical CDF and symmetric tails.
    # The extension uses the slope over the 10th to 25th (75th to 90th) percentiles.
    ref = train.to_numpy(float)
    values = x.to_numpy(float)
    q10, q25, q75, q90 = np.quantile(ref, [.1, .25, .75, .9])
    bw = .9 * min(ref.std(), (q75 - q25) / 1.349) * len(ref) ** (-.2)
    if bw <= 0 or min(q90 - q75, q25 - q10) <= 0:
        raise ValueError("Degenerate empirical distribution")
    mass = ndtr((values[:, None] - ref) / bw).sum(1)
    soft = ndtri((mass + .5) / (len(ref) + 1))
    slope = ndtri(.9) - ndtri(.75)
    tail = np.where(values > q90, ndtri(.9) + slope * (values - q90) / (q90 - q75),
                    np.where(values < q10, ndtri(.1) + slope * (values - q10) / (q25 - q10), old))
    return soft, np.clip(tail, -3.75, 3.75)


def adjust(train, future):
    if train.index.max() > 249 or future.index.min() < train.index.max() + 2:
        raise ValueError("Expected a Train prefix and a one-day embargo")
    if any(c in future for c in OUTCOMES):
        raise ValueError("Outcomes are not inference inputs")
    if not future.index.is_unique:
        raise ValueError("Duplicate day")
    reference = {c: np.sort(train[c].to_numpy()) for c in BASE}
    old = normal_scores(future, reference)
    smooth, tails = [], []
    for j, name in enumerate(BASE[:2]):
        a, b = tail_scores(train[name], future[name], old[:, j])
        # Impact of replacing one of three equally weighted normal scores by 50%.
        smooth.append((a - old[:, j]) / 6)
        tails.append((b - old[:, j]) / 6)
    delta = {}
    for name, arr in [("smooth", smooth), ("tail", tails)]:
        delta[name + "_return"], delta[name + "_turn"] = arr
        delta[name + "_both"] = arr[0] + arr[1]
    delta["soft_outliers"] = .5 * (2. * np.tanh(old / 2.) - old).mean(axis=1)
    delta["robust_vote"] = .25 * (np.median(old, axis=1) - old.mean(axis=1))
    sample = reference[BASE[2]]
    liquidity = future[BASE[2]].to_numpy()
    middle = sum(np.searchsorted(sample, liquidity, side=s) for s in ("left", "right")) * .5
    delta["liquidity_ties"] = (ndtri((middle + .5) / (len(sample) + 1)) - old[:, 2]) / 6

    # Fit a conservative correction to log-odds beyond dispersion. Suppress
    # reversal learned on Train when the last four transitions are persistent.
    dispersion = normal_scores(train, reference).mean(axis=1)[:, None]
    y = logit((train.rate * train.n + .5) / (train.n + 1)).to_numpy()
    target = y - Ridge(alpha=10.).fit(dispersion, y).predict(dispersion)
    transfer = 1 - np.tanh(np.maximum(future.persistence.to_numpy(), 0) / .05)
    for key, cols in FEATURES.items():
        center = train[cols].mean()
        scale = train[cols].std().clip(lower=1e-8)
        x, new = [((block[cols] - center) / scale).clip(-3, 3).to_numpy() for block in (train, future)]
        weight = Ridge(alpha=150., fit_intercept=False).fit(x, target).coef_
        delta["candle_" + key] = .5 * transfer * (new @ weight)
        if key != "all":
            continue
        parts = np.array_split(np.arange(len(x)), 3)
        estimates = np.stack([Ridge(alpha=50.).fit(x[ix], target[ix]).coef_ for ix in parts])
        # Only the terms with the same sign in all thirds survive.
        agree = (abs(np.sign(estimates).sum(axis=0)) == 3)
        delta["consistent"] = .5 * transfer * (new @ (weight * agree))
        delta["split_vote"] = .5 * transfer * np.median(new @ estimates.T, axis=1)
        # Remove variation already explained by observable signed breadth and closing pressure.
        drivers = ["breadth", "body", "closing", "persistence", *BASE]
        m, s = train[drivers].mean(), train[drivers].std().clip(lower=1e-8)
        z, z1 = [((block[drivers] - m) / s).clip(-3, 3).to_numpy() for block in (train, future)]
        projection = Ridge(alpha=5.).fit(z, x)
        coeff = Ridge(alpha=150., fit_intercept=False).fit(x - projection.predict(z), target).coef_
        delta["residual"] = .5 * transfer * ((new - projection.predict(z1)) @ coeff)
    delta["range_smooth"] = .5 * (delta["candle_range"] + delta["smooth_both"])
    delta["flow_tail"] = .5 * (delta["candle_flow"] + delta["tail_both"])
    delta["consistent_smooth"] = .5 * (delta["consistent"] + delta["smooth_both"])
    result = pd.DataFrame(delta, index=future.index)[list(NAMES)]
    if not np.isfinite(result).all().all():
        raise ValueError("Nonfinite correction")
    return result
