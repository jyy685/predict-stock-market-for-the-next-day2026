"""V16. Cross-sectional responses to next-day breadth, estimated on Train prefixes.

This module requires only the raw labeled panels. Forecast inputs never contain
the evaluation labels. Historical prediction files enter only review_v16.py.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
SEED = 20261216
KEYS = ["date_enc", "Stk_enc", "sample_id"]
LAGS = [f"up_lag{k}" for k in range(5)]
FIELDS = [f"feature{k:03d}" for k in (1, 2, 3, 11, 12, 13, 14)]
CORE = ["chg_iqr", "turn_iqr", "liq_sd"]
STATES = ["breadth", "mean5", "abs_today", "mean_abs", "persistence"]
FEATURES = [
    "size", "turn", "liq", "ret", "body", "high", "low", "up", "history",
    "streak", "range", "extreme", "size2", "turn2", "ret2", "abs_ret",
    "size_ret", "turn_ret", "size_turn", "size_history", "turn_history",
    "body_ret", "history_up", "ret_tail", "tail_sign", "flat", "missing",
]
FIXED_L2 = np.array([0.10, 0.15, 0.30])
STOCK_L2 = np.array([1000.0, 250.0, 700.0])
BANDS = ["constant", "direction", "imbalance"]


@dataclass
class Panel:
    keys: pd.DataFrame
    x: np.ndarray
    day: pd.DataFrame

    def __post_init__(self):
        if list(self.keys) != KEYS or set(self.day) != set(CORE + STATES + ["n"]):
            raise ValueError("The prediction panel must contain only whitelisted inputs")
        if not self.day.index.is_monotonic_increasing or not self.day.index.is_unique:
            raise ValueError("Dates must be sorted and unique")
        self.idx = self.day.index.get_indexer(self.keys.date_enc)
        if not np.array_equal(self.idx, np.repeat(np.arange(len(self.day)), self.day.n)):
            raise ValueError("Date coverage mismatch")
        if self.x.shape != (len(self.keys), len(FEATURES)):
            raise ValueError("Invalid design shape")
        if not np.isfinite(self.x).all() or not np.isfinite(self.day).all().all():
            raise ValueError("Missing inputs")
        self.stk = self.keys.Stk_enc.to_numpy()
        self.boundaries = np.r_[0, np.cumsum(self.day.n.to_numpy())]

    def cut(self, a, b):
        first, stop = np.searchsorted(self.keys.date_enc.to_numpy(), [a, b + 1])
        day = self.day.loc[a:b]
        np.testing.assert_array_equal(day.index, np.arange(a, b + 1))
        return Panel(self.keys.iloc[first:stop], self.x[first:stop], day)


def single_snapshot(df):
    """Compute ranks and transitions using just one available snapshot."""
    if "label" in df or df.date_enc.nunique() != 1:
        raise ValueError("Expected one unlabeled day")
    raw = df[FIELDS].to_numpy(float)
    flags = df[LAGS].to_numpy(float)
    n = len(raw)
    rank = (rankdata(raw, axis=0) - 0.5) / n - 0.5
    o, h, l, turn, size, r, liq = rank.T
    valid = flags >= 0
    if not np.isin(flags, [-1, 0, 1]).all() or not valid.any(0).all():
        raise ValueError("Invalid lag values")
    signed = np.where(valid, 2 * flags - 1, 0.0)
    up, history = signed[:, 0], signed[:, 1:].mean(1)
    streak = (signed == 1).all(1).astype(float) - (signed == -1).all(1)
    levels = (flags == 1).sum(0) / valid.sum(0)
    transitions = []
    for k in range(4):
        both = valid[:, k] & valid[:, k + 1]
        yes, no = both & (flags[:, k + 1] == 1), both & (flags[:, k + 1] == 0)
        transitions.append(flags[yes, k].mean() - flags[no, k].mean()
                           if yes.any() and no.any() else 0.0)
    good = (raw[:, :3] != 0).all(1)
    top = (raw[:, 1] == raw[:, 1].min()) & good
    bottom = (raw[:, 2] == raw[:, 2].max()) & good
    tail = abs(r) > 0.47
    x = np.column_stack([
        size, turn, liq, r, -o, h, l, up, history, streak, h - l,
        top.astype(float) - bottom, size**2, turn**2, r**2, abs(r),
        size*r, turn*r, size*turn, size*history, turn*history,
        -o*r, history*up, tail, tail*np.sign(r), top & bottom, ~valid.all(1),
    ])
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
    x = np.clip(x, -5.0, 5.0)
    x -= x.mean(0)
    return x.astype("float32"), dict(
        n=n, breadth=levels[0], mean5=levels.mean(), abs_today=abs(levels[0] - 0.5),
        mean_abs=abs(levels - 0.5).mean(), persistence=np.mean(transitions),
    )


def prepare(raw):
    if set(raw) != set(KEYS + LAGS + FIELDS):
        raise ValueError("Unexpected column in raw snapshot inputs")
    if raw.sample_id.duplicated().any() or raw.duplicated(KEYS[:2]).any():
        raise ValueError("Duplicate sample or date-stock pair")
    if not raw.date_enc.is_monotonic_increasing or not raw.date_enc.between(0, 292).all():
        raise ValueError("Only sorted observations within the defined date range are allowed")
    if raw.date_enc.max() >= 275:
        np.testing.assert_array_equal(raw.date_enc.unique(), np.arange(275, 293))
    groups = raw.groupby("date_enc", sort=True)
    daily = pd.DataFrame(index=groups.size().index)
    for col, name in [("feature013", "chg_iqr"), ("feature011", "turn_iqr")]:
        daily[name] = groups[col].quantile(0.75) - groups[col].quantile(0.25)
    # Shared dispersion definition includes float32 sample SD in sorted row order.
    daily["liq_sd"] = groups.feature014.std()
    vectors, states = [], []
    for _, part in groups:
        vector, state = single_snapshot(part)
        vectors.append(vector)
        states.append(state)
    daily = daily.join(pd.DataFrame(states, index=daily.index))
    return Panel(raw[KEYS], np.vstack(vectors), daily)


def read_panels(validation=False):
    ranges = {"Train": (0, 249)}
    if validation:
        ranges["Validation"] = (250, 274)
    pieces = []
    for name, (a, b) in ranges.items():
        frame = pd.read_parquet(name + ".parquet", columns=KEYS + LAGS + FIELDS + ["label"],
                                use_threads=False)
        np.testing.assert_array_equal(np.sort(frame.date_enc.unique()), np.arange(a, b + 1))
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Unexpected labels")
        pieces.append(frame)
    raw = pd.concat(pieces, ignore_index=True).sort_values(KEYS[:2]).reset_index(drop=True)
    y = raw.pop("label").to_numpy(float)
    return prepare(raw), y


def center(v, idx):
    n = np.bincount(idx)
    if not np.all(n):
        raise ValueError("Invalid chronological group IDs")
    mu = np.bincount(idx, weights=v) / n
    r = v - mu[idx]
    sd = np.sqrt(np.bincount(idx, weights=r*r) / n)
    return mu, r, sd


def unit(v, idx):
    _, r, sd = center(v, idx)
    return r / np.maximum(sd[idx], 1e-10)


def empirical(x, reference):
    hi = np.searchsorted(np.sort(reference), x, side="right")
    return ndtri(np.clip((hi - 0.5) / len(reference), 1e-4, 0.9999))


def stock_fit(ids, state, residual, weight, count, penalty=STOCK_L2):
    """A separate 3-by-3 penalized regression for each observed training ID."""
    k = state.shape[1]
    if len(penalty) != k or np.any(np.asarray(penalty) <= 0):
        raise ValueError("Each stock coefficient must have positive shrinkage")
    gram = np.tile(np.diag(penalty), (count, 1, 1)).astype(float)
    rhs = np.empty((count, k))
    for i in range(k):
        w = weight * state[:, i]
        rhs[:, i] = np.bincount(ids, weights=w*residual, minlength=count)
        for j in range(k):
            gram[:, i, j] += np.bincount(ids, weights=w*state[:, j], minlength=count)
    # Explicit trailing dimension also supports NumPy 2.x batched solves.
    return np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]


@dataclass
class Sensitivity:
    origin: int
    day: pd.DataFrame
    fixed: np.ndarray
    plain: np.ndarray
    names: pd.Index
    effects: np.ndarray
    unconditional: np.ndarray
    scale: StandardScaler
    amplitude: Ridge
    perm: np.ndarray

    @classmethod
    def fit(cls, train, y, origin, stock_l2=STOCK_L2):
        if origin == 275:
            if not np.array_equal(train.day.index, np.arange(250)):
                raise ValueError("Final fitting requires exactly Train dates 0 to 249")
        elif not 3 <= origin <= 250 or not np.array_equal(train.day.index, np.arange(origin - 1)):
            raise ValueError("Fit requires the exact Train prefix ending at origin minus two")
        if len(y) != len(train.idx) or not np.isin(y, [0, 1]).all():
            raise ValueError("Labels must match training rows")
        n = train.day.n.to_numpy(float)
        p = np.bincount(train.idx, weights=y) / n
        a = abs(p - 0.5)
        state = np.column_stack([np.ones_like(p), (p - 0.5) / 0.2, (a - a.mean()) / 0.1])
        residual = y - p[train.idx]
        # Sufficient statistics avoid materializing the entire interaction matrix.
        k = len(FEATURES)
        gram, rhs = np.zeros((3*k, 3*k)), np.zeros(3*k)
        for d, (lo, hi) in enumerate(zip(train.boundaries, train.boundaries[1:])):
            x = train.x[lo:hi].astype(float)
            gram += np.kron(np.outer(state[d], state[d]), x.T @ x / n[d])
            rhs += np.kron(state[d], x.T @ residual[lo:hi] / n[d])
        gram += np.diag(np.repeat(FIXED_L2 * len(n), k))
        fixed = np.linalg.solve(gram, rhs).reshape(3, k)
        plain = np.linalg.solve(gram[:k, :k], rhs[:k])
        fixed_pred = np.sum((train.x @ fixed.T) * state[train.idx], axis=1)
        names = pd.Index(np.unique(train.stk))
        ids = names.get_indexer(train.stk)
        weight = n.mean() / n[train.idx]
        args = (weight, len(names), stock_l2)
        effects = stock_fit(ids, state[train.idx], residual - fixed_pred, *args)
        direct = stock_fit(ids, state[train.idx], residual, *args)
        scale = StandardScaler().fit(train.day[STATES])
        amplitude = Ridge(alpha=150).fit(scale.transform(train.day[STATES]), state[:, 2])
        perm = np.random.default_rng(SEED+origin).permutation(len(names))
        return cls(origin, train.day.copy(), fixed, plain, names, effects, direct, scale, amplitude, perm)

    def check(self, obs):
        if self.origin == 275:
            if not np.array_equal(obs.day.index, np.arange(275, 293)):
                raise ValueError("Final inference requires exactly the 18 unlabeled days")
        elif obs.day.index.min() < self.origin or obs.day.index.max() > 274:
            raise ValueError("Prediction interval overlaps training, embargo or unseen period")
        if list(obs.keys) != KEYS or set(obs.day) != set(CORE + STATES + ["n"]):
            raise ValueError("Outcomes are forbidden at prediction")

    def raw_level(self, obs):
        """Dispersion plus a capped breadth term on persistent snapshots."""
        self.check(obs)
        z = np.column_stack([empirical(obs.day[c], self.day[c]) for c in CORE])
        trend = np.tanh(np.maximum(obs.day.persistence.to_numpy(), 0) / 0.05)
        breadth = empirical(obs.day.mean5, self.day.mean5)
        return z.mean(1) + 0.25 * trend * breadth

    def components(self, obs):
        self.check(obs)
        ix = self.names.get_indexer(obs.stk)
        valid = ix >= 0
        # Never let an unknown name match the final row via NumPy's -1 indexing.
        lookup = np.where(valid, ix, len(self.names))

        def access(matrix):
            return np.vstack([matrix, np.zeros((1, matrix.shape[1]))])[lookup]

        amp = self.amplitude.predict(np.clip(self.scale.transform(obs.day[STATES]), -4, 4))
        return dict(
            plain=obs.x @ self.plain, common=obs.x @ self.fixed.T, fitted=access(self.effects),
            direct=access(self.unconditional), shuffled=access(self.effects[self.perm]),
            known=valid, amp=np.clip(amp, -0.8, 0.8),
        )


def direction(level):
    # A bounded mapping for a relative score. It is not a calibrated probability.
    return (expit(0.4 * np.asarray(level)) - 0.5) / 0.2


def responses(components, idx, level):
    d = direction(level)[idx]
    a = components["amp"][idx]
    fixed, stock = components["common"], components["fitted"]
    total = fixed + stock

    def combine(mat, direction_term=d):
        return mat[:, 0] + direction_term * mat[:, 1] + a * mat[:, 2]

    return {
        "plain": components["plain"],
        "direction": fixed[:, 0] + d * fixed[:, 1],
        "common": combine(fixed),
        "id_only": combine(components["direct"]),
        "full": combine(total),
        "beta": d * stock[:, 1],
        "no_direction": combine(total, 0.0),
        "reverse": combine(total, -d),
        "shuffle_id": combine(fixed + components["shuffled"]),
    }


def independent(model, obs, components=None):
    """Standalone predictors, with no access to V12 data or saved scores."""
    level = model.raw_level(obs)
    if components is None:
        components = model.components(obs)
    values = responses(components, obs.idx, level)
    market = level[obs.idx]
    result = {"raw_day": market}
    result.update({"raw_"+name: market + 0.05 * unit(value, obs.idx)
                   for name, value in values.items() if name != "beta"})
    return result


def corrected(base, idx, components):
    """Small corrections to an external historical reference, holding day moments fixed."""
    base = np.asarray(base, dtype=float)
    if base.ndim != 1 or len(base) != len(idx) or not np.isfinite(base).all():
        raise ValueError("The external reference must be a finite row-aligned vector")
    mu, r, sigma = center(base, idx)
    if np.any(sigma <= 1e-10):
        raise ValueError("The external reference must have nonzero within-day dispersion")
    z = r / sigma[idx]
    values = responses(components, idx, mu)

    def blend(v, w=0.25):
        s = mu[idx] + sigma[idx] * unit((1-w)*z + w*unit(v, idx), idx)
        a, _, b = center(s, idx)
        np.testing.assert_allclose(a, mu, atol=1e-10, rtol=0)
        np.testing.assert_allclose(b, sigma, atol=1e-10, rtol=0)
        return s

    result = {"mix_"+k: blend(v) for k, v in values.items() if k != "id_only"}
    result["mix_half"] = blend(values["full"], 0.5)
    return result


def predict(model, obs, reference=None):
    """Score an unlabeled Panel. Optional raw V12 scores must be explicitly keyed.

    reference may be in any order, with columns sample_id, date_enc, base. The
    returned DataFrame follows obs.keys order. No files are accessed here.
    """
    comp = model.components(obs)
    if reference is None:
        scores = independent(model, obs, comp)
    else:
        if set(reference.columns) != {"sample_id", "date_enc", "base"} or len(reference) != len(obs.idx):
            raise ValueError("Expected sample_id, date_enc and base only, with identical coverage")
        if reference.sample_id.duplicated().any() or reference.sample_id.isna().any():
            raise ValueError("Invalid reference keys")
        ordered = reference.set_index("sample_id").reindex(obs.keys.sample_id)
        if not np.array_equal(ordered.date_enc.to_numpy(), obs.keys.date_enc.to_numpy()):
            raise ValueError("Mismatched dates or sample IDs")
        scores = corrected(ordered.base.to_numpy(), obs.idx, comp)
    return obs.keys.reset_index(drop=True).assign(**scores)
