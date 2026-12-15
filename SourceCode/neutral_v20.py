"""V20. Regularized all-pairs ranking with market-neutral gradient constraints.

Only V14's per-row static price features enter the fitted model. The optional
V14 historical score is combined after fitting and never enters the objective.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import features_v14 as ft

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
SEED = 20261220
L2 = 0.25
RISK = 8.0
MIX = 0.25
CACHE = Path("outputs/v14")
KEYS = ft.KEYS
RAW = ft.FRESH + ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW
RANKS = ["v_change_rank", "v_gap_rank", "v_intra_rank", "v_range_rank", "v_turn",
         "v_size", "v_liq_rank"]
CROSSES = [
    ("v_change_rank", "v_size"), ("v_change_rank", "v_turn"),
    ("v_gap_rank", "v_intra_rank"), ("v_intra_rank", "v_turn"),
    ("v_gap_rank", "v_turn"), ("v_range_rank", "v_turn"),
    ("v_location", "v_range_rank"), ("v_location", "v_gap_rank"),
    ("v_location", "v_change_rank"), ("v_turn", "v_lagmean"),
    ("v_size", "v_turn"), ("v_change_rank", "v_lagmean"),
]
FEATURES = RAW + [k+"_square" for k in RANKS] + [a+"*"+b for a, b in CROSSES]
NAMES = ["plain", "variance", "neutral", "stable", "fake_direction"]
CANDIDATES = ["stable", "hedge"]


@dataclass
class Panel:
    keys: pd.DataFrame
    day: pd.DataFrame
    x: np.ndarray
    strata: np.ndarray

    def __post_init__(self):
        self.validate()
        self.idx = self.day.index.get_indexer(self.keys.date_enc)
        self.edges = np.r_[0, self.day.n.to_numpy().cumsum()]
        if not np.array_equal(self.idx, np.repeat(np.arange(len(self.day)), self.day.n)):
            raise ValueError("Date coverage mismatch")

    def validate(self):
        if list(self.keys) != KEYS or list(self.day) != ["n", "today"]:
            raise ValueError("Unexpected predictor columns")
        if not self.day.index.is_monotonic_increasing or not self.day.index.is_unique:
            raise ValueError("Chronological dates required")
        if self.x.shape != (len(self.keys), len(FEATURES)) or len(self.strata) != len(self.keys):
            raise ValueError("Feature dimensions do not match")

    def cut(self, first, last):
        limits = np.searchsorted(self.keys.date_enc.to_numpy(), [first, last+1])
        rows = slice(*limits)
        day = self.day.loc[first:last]
        np.testing.assert_array_equal(day.index, np.arange(first, last+1))
        return Panel(self.keys.iloc[rows], day, self.x[rows], self.strata[rows])


def prepare(frame):
    """Build label-free daily features. Input is an ordered V14 feature frame."""
    if set(frame) != set(KEYS+RAW) or not len(frame):
        raise ValueError("Expected only the V14 feature cache columns")
    if frame.sample_id.duplicated().any() or frame.duplicated(["date_enc", "Stk_enc"]).any():
        raise ValueError("Duplicate row key")
    if not frame.date_enc.is_monotonic_increasing or not frame.date_enc.between(0, 292).all():
        raise ValueError("Unsorted or invalid dates")
    if frame.date_enc.max() >= 275 and not np.array_equal(frame.date_enc.unique(), np.arange(275, 293)):
        raise ValueError("Final observations must span all dates 275 to 292")
    nday = frame.groupby("date_enc").size()
    edges = np.r_[0, nday.to_numpy().cumsum()]
    today = np.empty(len(nday))
    z = np.empty((len(frame), len(FEATURES)), dtype=np.float32)
    strata = np.zeros(len(frame), np.int16)
    for j, (a, b) in enumerate(zip(edges, edges[1:])):
        part = frame.iloc[a:b]
        raw = part[RAW].to_numpy(float)
        if not np.isfinite(raw).all():
            raise ValueError("Invalid input")
        known = part.v_lag.to_numpy()
        if not np.isin(known, [0.0, 0.5, 1.0]).all() or np.all(known == 0.5):
            raise ValueError("Missing or malformed current breadth")
        today[j] = known[known != 0.5].mean(dtype=float)
        centered = raw-raw.mean(0)
        v = {name: centered[:, i] for i, name in enumerate(RAW)}
        extra = [v[name]**2 for name in RANKS] + [v[k]*v[h] for k, h in CROSSES]
        x = np.column_stack([raw, *extra])
        x = np.clip((x-x.mean(0))/np.maximum(x.std(0), 1e-9), -5, 5)
        z[a:b] = x-x.mean(0)
        for key, bins in [("v_change_rank", 8), ("v_turn", 4), ("v_size", 4)]:
            bucket = (part[key].to_numpy()*bins).astype(np.int16).clip(0, bins-1)
            strata[a:b] = strata[a:b]*bins + bucket
    day = pd.DataFrame(dict(n=nday, today=today))
    return Panel(frame[KEYS].reset_index(drop=True), day, z, strata)


def read_history(split="Train"):
    if split not in ("Train", "Validation"):
        raise ValueError("Historical panels only")
    frame = pd.read_parquet(CACHE/(split+"_features.parquet"), use_threads=False)
    truth = pd.read_parquet(split+".parquet", columns=KEYS+["label"], use_threads=False)
    truth = truth.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    dates = np.arange(250) if split == "Train" else np.arange(250, 275)
    np.testing.assert_array_equal(frame.date_enc.unique(), dates)
    for key in KEYS:
        np.testing.assert_array_equal(frame[key], truth[key])
    if not truth.label.isin([0, 1]).all():
        raise ValueError("Invalid outcomes")
    labels = truth.label.to_numpy(float)
    del truth
    return prepare(frame), labels


def pair_moments(x, y):
    """Exact mean and second moment of every positive-minus-negative pair."""
    pos = x[y == 1].astype(float, copy=False)
    neg = x[y == 0].astype(float, copy=False)
    if not len(pos) or not len(neg):
        raise ValueError("Both classes are required on each training day")
    p, q = pos.mean(0), neg.mean(0)
    moment = pos.T@pos/len(pos) + neg.T@neg/len(neg) - np.outer(p, q) - np.outer(q, p)
    return p-q, moment


def directions(p, today):
    centered = today-today.mean()
    dist = abs(today-0.5)
    h = np.column_stack([p, p>0.5, (p-0.5)*centered, (p-0.5)*(dist-dist.mean())])
    return (h-h.mean(0))/np.maximum(h.std(0), 1e-10)


def solve(q, gradient, constraints=None):
    w = np.linalg.solve(q, gradient)
    if constraints is not None:
        v = np.linalg.solve(q, constraints)
        multiplier = np.linalg.pinv(constraints.T @ v, rcond=1e-10) @ (constraints.T @ w)
        w -= v @ multiplier
        if np.max(np.abs(constraints.T @ w)) > 1e-8:
            raise ValueError("Neutrality constraints are numerically unstable")
    return w


def unit(x):
    centered = x-x.mean(axis=0)
    return centered/np.maximum(centered.std(axis=0), 1e-10)


def matched_permutation(strata, seed):
    rng = np.random.default_rng(seed)
    order = strata.argsort(kind="stable")
    shuffled = np.lexsort((rng.random(len(strata)), strata))
    lookup = np.empty_like(order)
    lookup[order] = shuffled
    np.testing.assert_array_equal(strata, strata[lookup])
    return lookup


def keyed_reference(obs, reference):
    if set(reference.columns) != {"sample_id", "date_enc", "nongraph"}:
        raise ValueError("Only identified raw nongraph scores are supported")
    if reference.sample_id.duplicated().any() or len(reference) != len(obs.keys):
        raise ValueError("Invalid coverage")
    ordered = reference.set_index("sample_id").reindex(obs.keys.sample_id)
    if not np.array_equal(ordered.date_enc.to_numpy(), obs.keys.date_enc.to_numpy()):
        raise ValueError("Unmatched reference dates")
    result = ordered.nongraph.to_numpy(float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite reference")
    return result


@dataclass
class NeutralRanker:
    origin: int
    weights: np.ndarray
    exposure: np.ndarray
    audit: pd.DataFrame

    @classmethod
    def fit(cls, train, y, origin):
        train.validate()
        if origin != 275 and not 3 <= origin <= 250:
            raise ValueError("Invalid training origin")
        expected = np.arange(250 if origin == 275 else origin-1)
        if not np.array_equal(train.day.index, expected):
            raise ValueError("Training must use the entire allowed prefix with an embargo")
        if len(y) != len(train.keys) or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("Invalid labels")
        n, k = len(train.day), len(FEATURES)
        g = np.empty((n, k))
        q = np.zeros((k, k))
        p = np.empty(n)
        for i, (a, b) in enumerate(zip(train.edges, train.edges[1:])):
            p[i] = y[a:b].mean()
            g[i], second = pair_moments(train.x[a:b], y[a:b])
            q += second/n
        h = directions(p, train.day.today.to_numpy())
        rng = np.random.default_rng(SEED+origin)
        d = g.T @ h/n
        fake = g.T @ h[rng.permutation(n)]/n
        mu = g.mean(0)
        q += L2*np.eye(k)
        risk_q = q + RISK*((g-mu).T@(g-mu)/n)
        w = np.column_stack([solve(q, mu), solve(risk_q, mu), solve(q, mu, d),
                             solve(risk_q, mu, d), solve(risk_q, mu, fake)])
        exposure = np.linalg.solve(q, d)
        audit = pd.DataFrame(dict(origin=origin, train_last=expected[-1], model=NAMES,
                                  mean_gap=(g@w).mean(0), sd_gap=(g@w).std(0),
                                  max_cov=abs(d.T@w).max(0), penalty=L2,
                                  risk=[0.0, RISK, 0.0, RISK, RISK]))
        return cls(origin, w, exposure, audit)

    def check(self, obs):
        obs.validate()
        if self.origin == 275:
            if not np.array_equal(obs.day.index, np.arange(275, 293)):
                raise ValueError("Only the exact final period is allowed")
        elif obs.day.index.min() < self.origin or obs.day.index.max() > 274:
            raise ValueError("Out of historical inference range")

    def rank(self, obs):
        """The standalone stock score has no market forecast or reference argument."""
        self.check(obs)
        result = np.empty(len(obs.idx))
        for a, b in zip(obs.edges, obs.edges[1:]):
            result[a:b] = unit(obs.x[a:b] @ self.weights[:, NAMES.index("stable")])
        return result

    def predict(self, obs, reference, controls=False):
        """Correct an identified V14 nongraph score, leaving daily moments untouched."""
        self.check(obs)
        base = keyed_reference(obs, reference)
        names = NAMES + ["hedge", "standalone", "reverse", "matched"] if controls else CANDIDATES
        scores = {k: np.empty(len(base)) for k in names}
        for j, (a, b) in enumerate(zip(obs.edges, obs.edges[1:])):
            x = obs.x[a:b].astype(float)
            mu, sd = base[a:b].mean(), base[a:b].std()
            if sd <= 1e-10:
                raise ValueError("The reference must have nonzero daily dispersion")
            old = (base[a:b]-mu)/sd
            preds = dict(zip(NAMES, unit(x @ self.weights).T))
            stable = preds["stable"]
            # Partial hedge using current-date predictors only, no realized regime.
            loading = unit(x @ self.exposure)
            projection = loading @ np.linalg.lstsq(loading, old, rcond=1e-8)[0]
            z = {"hedge": (1-MIX)*(old - 0.25*projection) + MIX*stable,
                 "stable": (1-MIX)*old + MIX*stable}
            if controls:
                perm = matched_permutation(obs.strata[a:b], SEED+int(obs.day.index[j]))
                preds.update(reverse=-stable, matched=stable[perm])
                z.update({key: (1-MIX)*old + MIX*value for key, value in preds.items()})
                z["standalone"] = stable
            for key in names:
                pred = mu+sd*unit(z[key])
                if abs(pred.mean()-mu) > 1e-9 or abs(pred.std()-sd) > 1e-9:
                    raise ValueError("Daily moments changed")
                scores[key][a:b] = pred
        return obs.keys.reset_index(drop=True).assign(**scores)
