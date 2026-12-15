"""Conditional five-session breadth forecast. No state carried between query dates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLAGS = [f"up_lag{i}" for i in range(4, -1, -1)]
RHO = np.array([-0.5, 0.0, 0.5])
PI = np.array([0.2, 0.6, 0.2])
P = 0.8 * np.eye(3) + 0.2 * PI[None, :]
SEED = 4226


def measurements(a):
    flag = np.asarray(a)
    if flag.ndim != 2 or flag.shape[1] != 5 or not np.isin(flag, (-1, 0, 1)).all():
        raise ValueError("Five observed binary flags, with -1 for missing, are required.")
    n = (flag >= 0).sum(axis=0)
    if n.min() == 0:
        raise ValueError("An entire lag is missing")
    breadth = np.arcsin(2.0 * (flag == 1).sum(axis=0) / n - 1)
    pairs = (flag[:, 1:] >= 0) & (flag[:, :-1] >= 0)
    left = flag[:, :-1] == 1
    right = flag[:, 1:] == 1
    n11 = (pairs & left & right).sum(axis=0).astype(float)
    n01 = (pairs & ~left & right).sum(axis=0).astype(float)
    n10 = (pairs & left & ~right).sum(axis=0).astype(float)
    n00 = (pairs & ~left & ~right).sum(axis=0).astype(float)
    den = np.sqrt((n11 + n01) * (n11 + n10) * (n00 + n01) * (n00 + n10))
    phi = np.divide(n11 * n00 - n01 * n10, den, out=np.zeros_like(den), where=den > 0)
    return breadth, phi


def panels(validation=False):
    parts = ["Train"] + (["Validation"] if validation else [])
    data = pd.concat(
        [pd.read_parquet(p + ".parquet", columns=["date_enc", "Stk_enc", *FLAGS]) for p in parts],
        ignore_index=True,
    )
    if data.duplicated(["date_enc", "Stk_enc"]).any():
        raise ValueError("Repeated stock in snapshot")
    seq = []
    check = []
    for day, g in data.groupby("date_enc", sort=True):
        if day != len(seq):
            raise ValueError("Non-contiguous date index in the evaluation frame")
        a = g[FLAGS].to_numpy()
        seq.append(measurements(a))
        # Control only. Hold today fixed and shuffle the four earlier observations together across stocks.
        order = np.r_[np.random.default_rng(SEED + int(day)).permutation(4), 4]
        check.append(measurements(a[:, order]))
    if len(seq) != (275 if validation else 250):
        raise ValueError("Unexpected date count")
    return [tuple(np.array(q) for q in zip(*rows, strict=True)) for rows in (seq, check)]


def emissions(prev, current, evidence, means):
    var = 1 - RHO**2
    loglike = -0.5 * (np.square(current[..., None] - RHO * prev[..., None]) / var + np.log(var))
    if means is not None:
        loglike -= 0.5 * (evidence[..., None] - means) ** 2
    return np.exp(loglike - loglike.max(axis=-1, keepdims=True))


def normalize(a):
    return a / a.sum(axis=-1, keepdims=True)


def posterior(e):
    f = np.zeros_like(e)
    b = np.ones_like(e)
    p = PI
    for t, likelihood in enumerate(e):
        p = normalize((p @ P) * likelihood)
        f[t] = p
    for t in range(len(e) - 2, -1, -1):
        b[t] = normalize(P @ (b[t + 1] * e[t + 1]))
    return normalize(f * b)


def filter_day(x, phi, means, memory=True):
    e = emissions(x[:, :-1], x[:, 1:], phi, means)
    p = np.tile(PI, (len(e), 1))
    for k in range(e.shape[1]):
        p = normalize((p @ P if memory else PI) * e[:, k])
    return (p @ P @ RHO) * x[:, -1], p


@dataclass(frozen=True)
class State:
    center: np.ndarray
    sd: np.ndarray
    means: np.ndarray
    slope: float

    def scaled(self, x, phi):
        xx = (x - self.center[0]) / self.sd[0]
        pp = (phi - self.center[1]) / self.sd[1]
        return np.clip(xx, -3, 3), np.clip(pp, -3, 3)

    def predict(self, observed, shuffled):
        x, q = self.scaled(*observed)
        cx, cq = self.scaled(*shuffled)
        np.testing.assert_allclose(cx[:, -1], x[:, -1])
        local = (x[:, 1:] * x[:, :-1]).sum(axis=1) / ((x[:, :-1] ** 2).sum(axis=1) + 4)
        score, post = filter_day(x, q, self.means)
        scores = dict(
            learned=score,
            fixed=filter_day(x, q, RHO)[0],
            breadth_only=filter_day(x, q, None)[0],
            opposite=filter_day(x, -q, self.means)[0],
            shuffled=filter_day(cx, cq, self.means)[0],
            memoryless=filter_day(x, q, self.means, False)[0],
            global_ar=self.slope * x[:, -1],
            local_ar=local * x[:, -1],
        )
        return scores, post


def fit(x, phi):
    if x.shape != (len(phi), 5) or phi.shape != (len(x), 4) or len(x) < 2:
        raise ValueError("Bad history")
    last = np.column_stack([x[:, -1], phi[:, -1]])
    cen = last.mean(axis=0)
    scale = np.maximum(last.std(axis=0), 1e-8)
    x, phi = State(cen, scale, RHO, 0).scaled(x, phi)
    prev, curr, evidence = x[:, -2], x[:, -1], phi[:, -1]
    m = RHO.copy()
    for _ in range(25):
        gamma = posterior(emissions(prev, curr, evidence, m))
        next_m = (gamma.T @ evidence + 12 * RHO) / (gamma.sum(axis=0) + 12)
        if np.abs(m - next_m).max() < 1e-9:
            m = next_m
            break
        m = next_m
    return State(cen, scale, m, float((curr @ prev) / (prev @ prev + 4)))
