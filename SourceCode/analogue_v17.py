"""V17 models. No old scores, outcomes from the prediction interval or row identifiers."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge

from features_v17 import PATH, TRANS, SHAPE, MIRROR, SEED, TARGET, VISIBLE

PRIMARY = ("joint", "mirror", "logit")
SHIFT = ("today", "path", *PRIMARY, "random")
NEIGHBOURS = ("today", "path", "joint", "mirror", "random")
K = 8
NULL_DRAWS = 200


def orient(x):
    """View prior movements relative to the current majority side, including falling days."""
    side = np.where(x.breadth.to_numpy() > .5, 1., -1.)
    z = x.copy()
    z[PATH[:5]] = z[PATH[:5]] - .5
    z[PATH + MIRROR] = z[PATH + MIRROR].mul(side, axis=0)
    z["side"] = side
    return z, side


def scale(ref, pred, cols):
    a, b = ref[cols].to_numpy(), pred[cols].to_numpy()
    m, s = a.mean(0), a.std(0).clip(min=1e-7)
    return np.clip((a-m)/s, -3., 3.), np.clip((b-m)/s, -3., 3.)


LOGIT_COLS = ["side", "breadth", "jump", "pulse", "slope", "accel", "phi_avg", "phi_now",
              "coherence", "path_sd", "chg_iqr","turn_iqr","liq_iqr","asym","close_pressure"]


def logistic(x, z, agreement):
    # The one-day shifted null can be all agreements since yesterday's y tracks today's input.
    if np.unique(agreement).size < 2:
        return np.full(len(z), agreement.mean())
    return LogisticRegression(C=.01, max_iter=500).fit(x,agreement).predict_proba(z)[:,1]


def controls(ref, obs, y):
    """A single knot at the Train median. Logit predicts agreement of the two majorities."""
    knot = ref.breadth.median()
    u = ref.assign(kink=(ref.breadth-knot).clip(lower=0.))
    v = obs.assign(kink=(obs.breadth-knot).clip(lower=0.))
    pred = {"historical_mean": np.full(len(obs), y.mean()), "continuation": obs.breadth.to_numpy(),
            "reversal": 1.-obs.breadth.to_numpy()}
    for key, cols in {"linear":["breadth", "mean5","jump","slope"],
                      "hinge":["breadth", "mean5","jump","slope","kink"]}.items():
        a, b = scale(u, v, cols)
        pred[key] = Ridge(alpha=100).fit(a, y).predict(b)
    a, r = orient(ref)
    b, s = orient(obs)
    x, z = scale(a, b, LOGIT_COLS)
    continued = (y > .5) == (r > 0)
    q = logistic(x, z, continued)
    amp = abs(y - .5).mean()
    pred["logit"] = .5 + s * (2*q-1) * amp
    return pred, q, dict(knot=float(knot), prior_continuation=continued.mean(), amplitude=amp)


def distances(ref, obs, key, rng):
    """Each group receives equal influence, independently of the number of features."""
    if key == "random":
        return rng.random((len(obs), len(ref))), .5, 1.
    if key == "mirror":
        ref, _ = orient(ref)
        obs, _ = orient(obs)
    groups = {"today":[["breadth"]], "path":[PATH],
              "joint":[PATH, TRANS, SHAPE], "mirror":[PATH, TRANS, SHAPE]}[key]
    train, query = [], []
    for cols in groups:
        a, b = scale(ref, obs, cols)
        train.append(cdist(a, a, "sqeuclidean") / len(cols))
        query.append(cdist(b, a, "sqeuclidean") / len(cols))
    d0 = np.sqrt(np.mean(train, 0))
    d = np.sqrt(np.mean(query, 0))
    history = ref.index.to_numpy()
    admissible = d0[(history[:,None] - history[None,:]) >= 6]
    mid, far = np.quantile(admissible, [.5, .9])
    return d, float(max(mid, 1e-8)), float(far)


def neighbours(ref, obs, key, count, rng):
    dates, fdates = ref.index.to_numpy(), obs.index.to_numpy()
    if dates.max() + 6 > fdates.min() or dates.max() > 249:
        raise ValueError("Overlapping query window")
    d, mid, far = distances(ref, obs, key, rng)
    weights = np.zeros_like(d)
    diagnostics, matches = [], []
    for i, order in enumerate(d.argsort(axis=1, kind="stable")):
        take, mask = [], np.ones(len(ref), bool)
        for j in order:
            if mask[j]:
                take.append(j)
                mask &= abs(dates-dates[j]) >= 6
                if len(take) == count:
                    break
        js = np.asarray(take)
        if (np.diff(np.sort(dates[js])) < 6).any():
            raise AssertionError("Overlapping analogue windows")
        ds = d[i, js]
        w = np.exp(-(ds-ds.min()) / (.5 * mid))
        w /= w.sum()
        ess = 1 / (w @ w)
        fallback = bool(ess < 4 or np.median(ds) > far)
        if not fallback:
            weights[i, js] = w
        diagnostics.append(dict(date_enc=int(fdates[i]), model=key, neighbours=len(js),
                                effective=ess, nearest_ratio=ds.min()/mid,
                                median_ratio=np.median(ds)/mid, fallback=int(fallback)))
        matches.extend(dict(date_enc=int(fdates[i]), model=key, neighbour=int(dates[j]),
                            distance=di, weight=wi, fallback=int(fallback))
                       for j, di, wi in zip(js, ds, weights[i,js]))
    return weights, diagnostics, matches


def nearest_rates(key, weights, refside, obsside, responses):
    """Apply one fixed query-by-history matrix to one or several historical label vectors."""
    y = np.atleast_2d(responses)
    prior = y.mean(1, keepdims=True)
    if key == "mirror":
        target = (y - .5) * refside[None, :]
        result = .5 + (target @ weights.T) * obsside[None, :]
    else:
        result = y @ weights.T
    return np.where(weights.sum(1)[None, :] > 0., result, prior)


def displacement(values, prior):
    return np.clip(values-prior, -.20, .20)


def forecast(train, obs, origin, count=K, controls_null=True, block_start=None):
    """Training data end at origin-2. All retrieval transforms use the shorter library."""
    if TARGET.intersection(obs.columns) or set(obs.columns) != set(VISIBLE):
        raise ValueError("Prediction inputs must be outcome-free")
    if (train.index.max() > min(origin-2, 249) or obs.index.min() < origin or obs.index.max() > 274
            or not train.index.is_unique or not obs.index.is_unique
            or not train.index.is_monotonic_increasing or not obs.index.is_monotonic_increasing):
        raise ValueError("Invalid time boundary")
    x = train[VISIBLE]
    y = train.rate.to_numpy()
    scores, q, meta = controls(x, obs, y)
    first = int(obs.index.min()) if block_start is None else int(block_start)
    if first < origin or first > obs.index.min():
        raise ValueError("Invalid retrieval block start")
    history = train.loc[:min(first-6, origin-2)]
    ref = history[VISIBLE]
    yr = history.rate.to_numpy()
    meta.update(train_end=int(train.index.max()), library_end=int(history.index.max()),
                days=len(obs), train_mean=y.mean(), lib_mean=yr.mean())
    _, r = orient(ref)
    _, s = orient(obs)
    priors = dict.fromkeys(NEIGHBOURS, yr.mean())
    priors["logit"] = y.mean()
    rng = np.random.default_rng(SEED + len(y))
    # Null permutations are confined to the eligible training library. All shifts are non-zero.
    if controls_null:
        perm = np.array([rng.permutation(yr) for _ in range(NULL_DRAWS)])
        shifts = np.array([np.roll(yr, shift) for shift in range(1, len(yr))])
    diag, match, nulls = [], [], {}
    for key in NEIGHBOURS:
        w, stats, js = neighbours(ref, obs, key, count, np.random.default_rng(SEED+1))
        diag.extend(stats)
        match.extend(js)
        scores[key] = nearest_rates(key, w, r, s, yr)[0]
        if key == "mirror":
            agree = ((yr > .5) == (r > 0)).astype(float)
            mirror_q = np.where(w.sum(1) > 0, w @ agree, agree.mean())
        if controls_null and key != "random":
            nulls[(key, "shuffle")] = nearest_rates(key, w, r, s, perm)
            nulls[(key, "circular")] = nearest_rates(key, w, r, s, shifts)
    if controls_null:
        # Refit the complete logistic head including its amplitude for each null intervention.
        xx, rr = orient(x)
        zz, ss = orient(obs)
        a, b = scale(xx, zz, LOGIT_COLS)
        for tag, draws in (("shuffle", [rng.permutation(y) for _ in range(NULL_DRAWS)]),
                           ("circular", [np.roll(y,d) for d in range(1,len(y))])):
            labels = [(draw>.5)==(rr>0) for draw in draws]
            meta["single_class_"+tag] = sum(int(np.unique(v).size < 2) for v in labels)
            qq = np.vstack([logistic(a, b, agreement) for agreement in labels])
            nulls[("logit",tag)] = .5 + ss[None,:]*(2*qq-1)*meta["amplitude"]
    effects = {name:displacement(scores[name], priors[name]) for name in SHIFT}
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Nonfinite market score")
    probs = pd.DataFrame(dict(date_enc=obs.index, q_logit=q, q_mirror=mirror_q,
                              q_constant=meta["prior_continuation"]))
    return scores, effects, probs, meta, pd.DataFrame(diag), pd.DataFrame(match), nulls
