"""Historical score transfer. Target inputs are states and the benchmark score only."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import score_panels as sp

METHODS = ("tie", "previous", "worst", "paired", "knn", "distribution", "anchor", "shrink")
SEED = 172903
B = sp.NAMES.index(sp.REF)
FAMILY = np.array(sp.FAMILIES)


def calendars(length, count, gap, size, seed):
    """Uniform distinct calendars via a bijection to ordinary subsets."""
    width = length - (gap - 1) * (count - 1)
    if count < 2 or gap < 1 or width < count:
        raise ValueError("Infeasible test calendar")
    rng = np.random.default_rng(seed)
    total = comb(width, count)
    if total < 4 * size:
        from itertools import combinations
        sample = np.array(list(combinations(range(width), count)))
        sample = sample[rng.choice(len(sample), min(size, total), replace=False)]
    else:
        rows = {}
        while len(rows) < size:
            rows[tuple(sorted(rng.choice(width, count, replace=False)))] = None
        sample = np.array(list(rows))
    return sample + (gap-1) * np.arange(count)


def paired(wins, pairs, sample):
    if sample.ndim != 2 or np.any(np.diff(sample, axis=1) <= 0):
        raise ValueError("Calendars must be sorted and unique within a draw")
    mask = np.zeros((len(sample), len(pairs)))
    mask[np.arange(len(sample))[:, None], sample] = 1.
    denom = sp.ev.quadratic(mask, pairs)
    return np.column_stack([sp.ev.quadratic(mask, w)/denom for w in wins])


@lru_cache(None)
def history(start, n, gap):
    dates, _, wins, pairs = sp.read(start, start, start+48)
    idx = calendars(len(dates), n, gap, 512, SEED + start + n * 10 + gap)
    return dates[idx], paired(wins, pairs, idx), wins.sum((1,2))/pairs.sum()


def states():
    frame = pd.read_parquet(sp.sf.CACHE / "daily.parquet", columns=list(sp.STATE))
    np.testing.assert_array_equal(frame.index, np.arange(293))
    if tuple(frame.columns) != sp.STATE or not np.isfinite(frame).all().all():
        raise ValueError("Invalid observable states")
    return frame


def normalize(x):
    return x / x.sum(axis=1, keepdims=True)


def bounded(x, uniform):
    # Cap relative mass, retain background probability, fall back on low support.
    w = normalize(np.clip(x, 1.e-100, None))
    w = normalize(np.minimum(w, 6. * uniform))
    return np.where((w*w).sum(axis=1, keepdims=True) <= 6./w.shape[1],
                    .8*w + .2*uniform, uniform)


def weights(hist, target, observed, known, score):
    """KNN = votes from individual target days. Distribution = distances between sets."""
    if tuple(observed.columns) != sp.STATE:
        raise ValueError("Only the declared market state variables are allowed")
    if hist.max()+1 >= target.min() or hist.max() > 249:
        raise ValueError("History and target violate the label embargo")
    if not np.isfinite(known).all() or not np.all((known >= 0) & (known <= 1)):
        raise ValueError("Missing reference AUC")
    ids, counts = np.unique(hist, return_counts=True)
    pool = observed.loc[ids].to_numpy()
    mu, sd = pool.mean(0), np.maximum(pool.std(0), 1e-8)
    z = ((observed.to_numpy()-mu)/sd).clip(-4, 4)
    # Build per-date probabilities so frequently sampled days do not gain extra votes.
    u, v = np.unique(target, return_inverse=True)
    dist = cdist(z[u], z[ids]) / np.sqrt(z.shape[1])
    near = np.argsort(dist, axis=1, kind="stable")[:, :8]
    votes = np.zeros_like(dist)
    ix = np.arange(len(dist))[:, None]
    votes[ix, near] = 1./(.25 + dist[ix, near])
    votes = normalize(votes)[v.reshape(target.shape)].mean(1)
    day_matrix = np.zeros((len(hist), len(ids)))
    day_matrix[np.arange(len(hist))[:, None], np.searchsorted(ids, hist)] = 1.
    day_matrix /= hist.shape[1]
    uniform = np.full((len(target), len(hist)), 1./len(hist))
    knn = bounded((votes / counts) @ day_matrix.T, uniform)

    def signature(idx):
        x = z[idx]
        return np.column_stack((x.mean(1), x.std(1)))
    source = signature(hist)
    scale = np.maximum(source.std(0), .15)
    diff = cdist(signature(target)/scale, source/scale, metric="sqeuclidean") / source.shape[1]
    # Broad kernel to avoid a single analog dominating short records.
    match = np.exp(-np.minimum(diff, 60.))
    distribution = bounded(match, uniform)
    bandwidth = max(np.std(score) * .5, .015)
    constraint = np.exp(-.5 * np.minimum(((known[:, None]-score)/bandwidth)**2, 100.))
    anchor = bounded(match * constraint, uniform)
    outside = (dist.min(1)[v.reshape(target.shape)].mean(1) > 1.5)
    for w in (knn, distribution, anchor):
        w[outside] = uniform[outside]
    weights_by_method = dict(paired=uniform, knn=knn, distribution=distribution, anchor=anchor)
    fallback = {k: np.all(w == uniform, axis=1) if k != "paired" else np.zeros(len(w), bool)
                for k, w in weights_by_method.items()}
    return weights_by_method, day_matrix, fallback


@dataclass
class Lesson:
    start: int
    end: int
    projected: np.ndarray
    truth: np.ndarray


def shrinkage(lessons, cutoff, ref):
    """Only earlier simulated contests from other candidate families inform the slope."""
    result = np.full(len(sp.NAMES), .5)
    for family in np.unique(FAMILY):
        keep = (FAMILY != family) & (np.arange(len(FAMILY)) != ref)
        numer, denom = .5 * .01**2, .01**2
        for past in lessons:
            if past.end > cutoff - 2 or past.end > 249:
                raise ValueError("Cannot use target or future results for shrinkage")
            x = past.projected[:, keep]
            y = past.truth[:, keep]
            numer += np.mean(x*y)
            denom += np.mean(x*x)
        result[FAMILY == family] = np.clip(numer/denom, 0., 1.)
    return result


def quantiles(x, weights, levels=(.10, .90)):
    result = np.empty((len(levels), len(weights), x.shape[1]))
    for j, col in enumerate(x.T):
        idx = np.argsort(col)
        cdf = np.cumsum(weights[:, idx], axis=1)
        for l, q in enumerate(levels):
            result[l, :, j] = col[idx[np.argmax(cdf >= q, axis=1)]]
    return result


def project(target, known, observed, origins, n, gap, lessons, ref=B):
    """Never accepts target results other than one scalar per benchmark and calendar."""
    if set(origins) - set(sp.ev.ORIGINS) or len(set(origins)) != len(origins):
        raise ValueError("Expected distinct Train origins")
    known = np.asarray(known)
    if known.shape != (len(target),):
        raise ValueError("One benchmark result required per calendar")
    panels = [history(o, n, gap) for o in origins]
    dates = np.vstack([p[0] for p in panels])
    scores = np.vstack([p[1] for p in panels])
    delta = scores - scores[:, [ref]]
    wt, by_day, fallback = weights(dates, target, observed, known, scores[:, ref])
    means = {k: w @ delta for k, w in wt.items()}
    lam = shrinkage(lessons, int(target.min()), ref)
    sparse = np.stack([history(o, 4, 12)[1].mean(0) for o in origins]).min(0)
    estimates = {"tie": np.zeros_like(means["paired"]), "previous": panels[-1][2] - known[:, None],
                 "worst": np.broadcast_to(sparse-sparse[ref], means["paired"].shape),
                 **means, "shrink": means["anchor"]*lam}
    # Band widths from empirical, paired variation. Shrinking a mean does not
    # shrink forecast uncertainty. Test the bands rather than assume coverage.
    pred, bands = {}, {}
    qs = {key: quantiles(delta, w) - means[key][None] for key, w in wt.items()}
    for method, change in estimates.items():
        method_weights = "anchor" if method == "shrink" else method if method in wt else "paired"
        pred[method] = np.clip(known[:, None]+change, 0., 1.)
        bands[method] = np.clip(pred[method][None]+qs[method_weights], 0., 1.)
    support = {k: 1./np.sum((w @ by_day)**2, axis=1) for k, w in wt.items()}
    return pred, bands, dict(coeff=lam, days=support, fallback=fallback, delta=delta, weights=wt,
                             hist=dates, previous_end=max(origins)+48)


def forward(target_origin, stop, protocol, observed, lessons, ref=B):
    start = 100 if protocol == "frozen" else target_origin
    dates, _, w, p = sp.read(start, target_origin, stop)
    if protocol == "count":
        n = hist_n = 18
        gap = 2 if len(dates) >= 35 else 1
    elif protocol == "gap":
        n = hist_n = 4 if len(dates) >= 37 else 2
        gap = 12
    elif protocol == "frozen":
        n, hist_n, gap = 8, 4, 12
    else:
        raise ValueError(protocol)
    idx = calendars(len(dates), n, gap, 128, SEED + target_origin + 1000*n)
    known = paired(w[[ref]], p, idx)[:, 0]
    past = [o for o in sp.ev.ORIGINS if o+48 < target_origin-1]
    pred, bands, aux = project(dates[idx], known, observed, past, hist_n, gap, lessons, ref)
    # Reveal the rest only after predictions and bands are fixed.
    scores = paired(w, p, idx)
    lesson = Lesson(target_origin, stop, pred["anchor"]-known[:, None], scores-known[:, None])
    folds = []
    for method in METHODS:
        lo, hi = bands[method]
        result = pred[method]
        diff = result - known[:, None]
        truth = scores - known[:, None]
        err = result - scores
        for j, name in enumerate(sp.NAMES):
            if j == ref:
                continue
            key = "anchor" if method == "shrink" else method if method in aux["days"] else "paired"
            folds.append(dict(protocol=protocol, origin=target_origin, stop=stop, method=method,
                              candidate=name, group="prior" if name in sp.OLD else "new",
                              last_history=aux["previous_end"], drawn=len(idx), days=n, gap=gap,
                              effective_days=aux["days"][key].mean(), fallback=aux["fallback"][key].mean(),
                              slope=aux["coeff"][j] if method == "shrink" else np.nan,
                              mae=np.abs(err[:, j]).mean(), bias=err[:, j].mean(),
                              called=(np.abs(diff[:, j]) > 1e-12).mean(),
                              direction=(diff[:, j]*truth[:, j] > 0.).mean(),
                              coverage=((scores[:, j] >= lo[:, j]) & (scores[:, j] <= hi[:, j])).mean(),
                              width=(hi[:, j]-lo[:, j]).mean(), gain=truth[:, j].mean()))
    return lesson, folds
