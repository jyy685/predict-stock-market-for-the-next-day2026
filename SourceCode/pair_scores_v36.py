"""Historical date-pair matrices and forecasting rules. No private or Test rows."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import market_evaluation as metrics
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path("Results/V36")
RECORD = Path("experiments/score_v36.json")
SEED = 2026121536
OLD = ("V3", "V4", "V5 stable", "V5 aggressive", "V7-A", "V8-B", "V8-A", "V9", "size_safe")
NAMES = (*OLD, "V12", "V21")
BASE = NAMES.index("V8-B")
WINDOWS = {
    "100": (100, 100, 149),
    "150": (150, 150, 199),
    "200": (200, 200, 249),
    "validation": (250, 250, 274),
    "frozen": (100, 150, 249),
}


@dataclass(frozen=True)
class Table:
    days: np.ndarray
    wins: np.ndarray
    den: np.ndarray

    def subset(self, mask):
        return Table(self.days[mask], self.wins[:, mask, :][:, :, mask], self.den[np.ix_(mask, mask)])

    def complete(self):
        return self.wins.sum(axis=(1, 2)) / self.den.sum()

    def samples(self, indices):
        masks = np.zeros((len(indices), len(self.days)))
        masks[np.arange(len(masks))[:, None], indices] = 1
        if (masks.sum(1) != indices.shape[1]).any():
            raise ValueError("Sampling without replacement required")
        total = metrics.quadratic(masks, self.den)
        return np.column_stack([metrics.quadratic(masks, w) / total for w in self.wins])

    def phase(self):
        groups = []
        for i in range(12):
            keep = (self.days - self.days[0]) % 12 == i
            if not keep.any():
                raise ValueError("Missing rotation")
            groups.append(self.subset(keep).complete())
        return np.mean(groups, axis=0)


def panel(key):
    origin, a, b = WINDOWS[key]
    with np.load(Path("outputs/score_v11") / (str(origin) + ".npz")) as f:
        names = f["names"].tolist()
        select = (f["days"] >= a) & (f["days"] <= b)
        days = f["days"][select]
        den = f["pairs"][np.ix_(select, select)]
        wins = f["wins"][[names.index(k) for k in OLD]][:, select, :][:, :, select]
    np.testing.assert_array_equal(days, np.arange(a, b + 1))
    if (den <= 0).any():
        raise ValueError("Empty date class")
    with np.load(Path("outputs/v21") / (key + ".npz")) as g:
        dates = g["date"]
        y = g["label"]
        all_days, counts = np.unique(dates, return_counts=True)
        np.testing.assert_array_equal(days, all_days)
        np.testing.assert_array_equal(dates, np.repeat(all_days, counts))
        edges = np.r_[0, counts.cumsum()]
        pos = np.add.reduceat(y, edges[:-1]).astype(float)
        np.testing.assert_array_equal(den, np.outer(pos, counts - pos))
        added = []
        for name in ("V12", "V21"):
            new = metrics.compare_matrix(y, g[name], edges)
            np.testing.assert_allclose(new.sum() / den.sum(), roc_auc_score(y, g[name]), atol=1e-12, rtol=0)
            added.append(new)
    return Table(days, np.concatenate([wins, np.stack(added)], axis=0), den)


def draw(n, k, spacing, reps, seed):
    # Removing spacing-1 slots between neighbors gives a bijection with ordinary subsets.
    width = n - (k - 1) * (spacing - 1)
    if k < 2 or spacing < 1 or width < k:
        raise ValueError("Not enough dates")
    rng = np.random.default_rng(seed)
    x = np.argpartition(rng.random((reps, width)), k - 1, axis=1)[:, :k]
    return np.sort(x, axis=1) + np.arange(k) * (spacing - 1)


def projected(score, k):
    """Ratio of weighted counts and leave-one-date-out variants."""

    def moments(w):
        same = np.diagonal(w, axis1=-2, axis2=-1)
        total = w.sum(axis=(-2, -1))
        same_total = same.sum(-1)
        n = w.shape[-1]

        def ratio(t, d, n_dates):
            return d + (k - 1) / (n_dates - 1) * (t - d)

        removed = total[..., None] - w.sum(-1) - w.sum(-2) + same
        return ratio(total, same_total, n), ratio(removed, same_total[..., None] - same, n - 1)

    if k >= len(score.days):
        raise ValueError("The deletion fit requires k <= n-1")
    a, b = moments(score.wins)
    p, q = moments(score.den)
    return a / p, b / q


def forecast(train, observed, k, base=BASE):
    # This function accepts one known baseline score per simulation. No challenge labels or scores.
    observed = np.asarray(observed, float)
    if observed.ndim != 1 or not np.isfinite(observed).all() or np.any((observed < 0) | (observed > 1)):
        raise ValueError("Expected a vector of observed reference AUC values")
    hat, loo = projected(train, k)
    delta = hat - hat[base]
    x = loo[base] - loo[base].mean()
    moves = loo - loo[[base]]
    numerator = (moves - moves.mean(axis=1, keepdims=True)) @ x
    beta = numerator / (x @ x) if x @ x > 1e-18 else np.zeros_like(numerator)
    raw = train.complete()
    phase = train.phase()
    count = np.broadcast_to(delta, (len(observed), len(hat))).copy()
    shift = (observed - hat[base])[:, None] * beta
    return {
        "tie": np.zeros_like(count),
        "mean": np.broadcast_to(raw - raw[base], count.shape),
        "phase": np.broadcast_to(phase - phase[base], count.shape),
        "count": count,
        "linear": count + shift,
        "half": count + 0.5 * shift,
    }, beta


def distance(tables, scores):
    records = []
    for i, j in combinations(range(len(scores)), 2):
        actual = float(abs(scores[j] - scores[i]))
        mse = []
        cross = []
        daily = []
        rolling = []
        first = []
        second = []
        for t in tables:
            gap = (t.wins[j] - t.wins[i]) / t.den
            m = ~np.eye(len(t.days), dtype=bool)
            mse.append(np.average(gap**2, weights=t.den))
            cross.append(np.average(gap[m] ** 2, weights=t.den[m]))
            daily.extend(np.diag(gap))
            rolling.append(t.complete()[j] - t.complete()[i])
            first.extend(np.diag(t.wins[i]) / np.diag(t.den))
            second.extend(np.diag(t.wins[j]) / np.diag(t.den))
        records.append(
            dict(
                a=NAMES[i],
                b=NAMES[j],
                public_gap=actual,
                history_gap=abs(np.mean(rolling)),
                pair_rms=np.sqrt(np.mean(mse)),
                cross_rms=np.sqrt(np.mean(cross)),
                daily_rms=np.sqrt(np.mean(np.square(daily))),
                daily_corr=np.corrcoef(first, second)[0, 1],
                largest_daily=max(abs(np.asarray(daily))),
            )
        )
    return pd.DataFrame(records)
