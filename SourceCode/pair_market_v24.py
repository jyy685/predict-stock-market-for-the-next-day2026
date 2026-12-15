"""V24. Fit small market-score displacements on out-of-sample V21 margins."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import minimize
from scipy.special import expit, ndtr, ndtri
from sklearn.linear_model import Ridge

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
STEP, NOISE, CAP, PENALTY = 0.005, 0.20, 0.10, 0.05
SEED = 20261224
EARLY, MIN_GAP = 50, 12
CANDIDATES = ("day_cost", "stock_cost")
COLS = ["trend", "pulse", "hot_close", "open_vs_intra", "open_spread",
        "limit_diff", "activity", "impact"]
OLD = ["n", "breadth", "mean5", "persistence", "closing_hot", "closing_cold"]
PRICE = ["today", "week", "imbalance", "body_positive", "gap_iqr", "day_range", "limit_diff"]
GRID = ["n", "turn_mass", "liq_mass", "gap_impact", "intra_impact"]


def observables(old, price, grid):
    if set(old) != set(OLD) or set(price) != set(PRICE) or set(grid) != set(GRID):
        raise ValueError("Only the declared snapshot inputs are allowed")
    np.testing.assert_array_equal(old.index, price.index)
    np.testing.assert_array_equal(old.index, grid.index)
    np.testing.assert_array_equal(old.n, grid.n)
    np.testing.assert_allclose(old.breadth, price.today, rtol=0, atol=1e-9)
    np.testing.assert_allclose(old.mean5, price.week, rtol=0, atol=1e-9)
    result = pd.DataFrame(dict(
        trend=(old.breadth-0.5)*np.tanh(old.persistence/0.05),
        pulse=old.breadth-old.mean5,
        hot_close=old.closing_hot-old.closing_cold,
        open_vs_intra=(1+price.imbalance)/2-price.body_positive,
        open_spread=np.log((price.gap_iqr+1e-6)/(price.day_range+1e-6)),
        limit_diff=price.limit_diff,
        activity=np.log((grid.turn_mass+1)/(grid.liq_mass+1)),
        impact=np.log((grid.gap_impact+1e-6)/(grid.intra_impact+1e-6)),
    ))
    check(result)
    return result


def check(frame):
    if (list(frame) != COLS or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("Expected a finite ordered table of observable factors")


def history(split):
    if split not in ["Train", "Validation"]:
        raise ValueError("Historical data only")
    first, last = (0, 249) if split == "Train" else (250, 274)
    old = pd.read_parquet("outputs/market_v5/daily.parquet", columns=OLD, use_threads=False,
                          filters=[("date_enc", ">=", first), ("date_enc", "<=", last)])
    price = pd.read_parquet(f"outputs/v14/{split}_market.parquet", columns=PRICE, use_threads=False)
    grid = pd.read_parquet(f"outputs/v19/{split}_daily.parquet", columns=GRID, use_threads=False)
    np.testing.assert_array_equal(old.index, np.arange(first, last+1))
    keys = pd.read_parquet(split+".parquet", columns=["date_enc", "Stk_enc", "sample_id", "label"],
                           use_threads=False).sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    if keys.sample_id.duplicated().any() or not keys.label.isin([0, 1]).all():
        raise ValueError("Unexpected historical panel")
    np.testing.assert_array_equal(keys.groupby("date_enc").size(), old.n)
    return observables(old, price, grid), keys


def aligned(period, origin, first, last, keys):
    """Recheck V21 prediction order against the same dates in the row-ID archive."""
    if origin > first or last > 274 or first > last:
        raise ValueError("Invalid historical block")
    suffix = "offset_" if period.startswith("offset_") else "baseline_"
    prefix = Path("outputs/v10") / f"{suffix}{origin}.parquet"
    previous = pd.read_parquet(prefix, columns=["date_enc", "sample_id", "label"], use_threads=False,
                               filters=[("date_enc", ">=", first), ("date_enc", "<=", last)])
    rows = keys.loc[keys.date_enc.between(first, last)]
    for k in previous:
        np.testing.assert_array_equal(rows[k], previous[k])
    with np.load(Path("outputs/v21")/(period+".npz")) as f:
        dates = f["date"]
        mask = (dates>=first)&(dates<=last)
        np.testing.assert_array_equal(dates[mask], rows.date_enc)
        np.testing.assert_array_equal(f["label"][mask], rows.label)
        score = f["V21"][mask].astype(float)
    return rows.date_enc.to_numpy(), rows.label.to_numpy(float), score


def transform(frame, prior):
    check(frame)
    z = []
    for name in COLS:
        ordered = prior[name]
        x = frame[name].to_numpy()
        mid = (np.searchsorted(ordered, x, "right")+np.searchsorted(ordered, x, "left"))/2
        rank = np.clip(mid/len(ordered), 1e-6, 1-1e-6)
        z.append(np.clip(ndtri(rank), -2.5, 2.5))
    return np.column_stack(z)


def deposit(values, idx, size, start, bins, step):
    """Mass-preserving linear deposition onto the two adjacent grid points."""
    u = (values-start)/step
    left = np.floor(u).astype(int)
    frac = u-left
    if left.min() < 0 or left.max()+1 >= bins:
        raise ValueError("Histogram does not cover the residual scores")
    key = idx*bins+left
    a = np.bincount(key, weights=1-frac, minlength=size*bins)
    b = np.bincount(key+1, weights=frac, minlength=size*bins)
    return (a+b).reshape(size, bins)


@dataclass
class DatePairs:
    days: np.ndarray
    i: np.ndarray
    j: np.ndarray
    count: np.ndarray
    positives: np.ndarray
    market: np.ndarray
    margins: np.ndarray
    signed: np.ndarray

    @property
    def normalizer(self):
        return np.sum(abs(self.signed))

    @property
    def rate(self):
        return self.positives/self.count

    @classmethod
    def make(cls, dates, y, s, gap=MIN_GAP):
        if len(y) != len(s) or len(y) != len(dates) or not np.isfinite(s).all():
            raise ValueError("Mismatched training scores")
        if np.max(dates)>249 or not np.isin(y, [0, 1]).all() or np.any(np.diff(dates)<0):
            raise ValueError("Only sorted Train records are eligible")
        days, ids, n = np.unique(dates, return_inverse=True, return_counts=True)
        n = n.astype(float)
        p = np.bincount(ids, weights=y)
        level = np.bincount(ids, weights=s)/n
        i, j = np.triu_indices(len(days), 1)
        keep = days[j]-days[i]>=gap
        i, j = i[keep], j[keep]
        signed = p[i]*(n[j]-p[j])-(n[i]-p[i])*p[j]
        if not len(i) or not abs(signed).sum() or np.any((p<=0)|(p>=n)):
            raise ValueError("No informative eligible pairs or classes")
        np.testing.assert_allclose(signed, n[i]*n[j]*(p[i]/n[i]-p[j]/n[j]), rtol=0, atol=1e-7)
        return cls(days, i, j, n, p, level, level[i]-level[j], signed), ids


@dataclass
class Utility:
    pair: np.ndarray
    margin: np.ndarray
    mass: np.ndarray
    count: int

    @classmethod
    def collapsed(cls, p):
        return cls(np.arange(len(p.i)), p.margins, p.signed/p.normalizer, len(p.i))

    @classmethod
    def empirical(cls, p, idx, y, scores, step=STEP):
        """Signed cross-correlation counts positive-negative wins in BOTH directions."""
        residual = scores-p.market[idx]
        start = (np.floor(residual.min()/step)-1)*step
        bins = int(np.ceil((residual.max()-start)/step))+2
        if bins > 2048:
            raise ValueError("Unusual stock dispersion")
        count = len(p.days)
        hist = []
        for target in [1, 0]:
            mask = y == target
            h = deposit(residual[mask], idx[mask], count, start, bins, step)
            np.testing.assert_allclose(h.sum(1), p.positives if target else p.count-p.positives,
                                       rtol=0, atol=1e-8)
            hist.append(h)
        fft_n = next_fast_len(2*bins-1)
        pos, neg = [rfft(h, n=fft_n, axis=1, workers=1) for h in hist]
        p_rev, n_rev = [rfft(h[:, ::-1], n=fft_n, axis=1, workers=1) for h in hist]
        pair_list, margins, weights = [], [], []
        lags = np.arange(1-bins, bins)*step
        for a in range(0, len(p.i), 256):
            i, j = p.i[a:a+256], p.j[a:a+256]
            freq = pos[i]*n_rev[j]-neg[i]*p_rev[j]
            net = irfft(freq, n=fft_n, axis=1, workers=1)[:, :len(lags)]
            np.testing.assert_allclose(net.sum(1), p.signed[a:a+len(i)], rtol=0, atol=1e-6)
            m = p.margins[a:a+len(i), None]+lags[None, :]
            # Even the maximal 2*CAP displacement stays at least 8 Gaussian SD
            # from the boundary for omitted tails. Constants cancel in gains.
            row, col = np.nonzero((abs(net)>1e-8)&(abs(m)<=8*NOISE+2*CAP))
            pair_list.append((row+a).astype(np.int32))
            margins.append(m[row, col])
            weights.append(net[row, col]/p.normalizer)
        return cls(np.concatenate(pair_list), np.concatenate(margins),
                   np.concatenate(weights), len(p.i))

    def value_grad(self, movement):
        u = (self.margin+movement[self.pair])/NOISE
        value = self.mass@ndtr(u)
        weights = self.mass*np.exp(-0.5*u*u)/(NOISE*np.sqrt(2*np.pi))
        return float(value), np.bincount(self.pair, weights=weights, minlength=self.count)


def optimize(func, size):
    result = minimize(func, np.zeros(size), jac=True, method="L-BFGS-B",
                      options=dict(gtol=1e-8, maxiter=100, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x, dict(steps=int(result.nit), objective=float(result.fun),
                          max_gradient=float(abs(result.jac).max()))


def anchored_loss(beta, x, pairs, utility, initial):
    gate = np.tanh(x@beta)
    delta = CAP*gate
    value, d_pair = utility.value_grad(delta[pairs.i]-delta[pairs.j])
    d_day = (np.bincount(pairs.i, weights=d_pair, minlength=len(x))
             - np.bincount(pairs.j, weights=d_pair, minlength=len(x)))
    grad = -x.T@(CAP*(1-gate**2)*d_day) + 2*PENALTY*beta
    return initial-value + PENALTY*(beta@beta), grad


def fit_anchor(x, p, utility):
    initial = utility.value_grad(np.zeros(len(p.i)))[0]
    return optimize(lambda b: anchored_loss(b, x, p, utility, initial), x.shape[1])


def logistic_control(x, p):
    d = (x[p.i]-x[p.j])*np.sign(p.signed)[:, None]
    w = abs(p.signed)/p.normalizer

    def objective(beta):
        z = d@beta
        return w@np.logaddexp(0, -z)+0.25*(beta@beta), -d.T@(w*expit(-z))+0.5*beta

    return optimize(objective, x.shape[1])


@dataclass
class PairMarket:
    origin: int
    prior: dict
    coefficients: dict
    bias: float
    audit: list

    @classmethod
    def fit(cls, origin, day, dates, y, baseline):
        check(day)
        if not 75 <= origin <= 250 or not np.array_equal(day.index, np.arange(EARLY, origin-1)):
            raise ValueError("Expected exactly the early OOF prefix through origin minus two")
        p, idx = DatePairs.make(dates, y, baseline)
        np.testing.assert_array_equal(p.days, day.index)
        prior = {name: np.sort(day[name].to_numpy()) for name in COLS}
        x = transform(day, prior)
        coeff, audit = {}, []
        reg = Ridge(alpha=100).fit(x, p.rate)
        coeff["ridge"] = reg.coef_/CAP
        bias = (reg.intercept_-p.rate.mean())/CAP
        diag = dict(origin=origin, start=int(p.days[0]), end=int(p.days[-1]), n_days=len(day),
                    pairs=len(p.i), gap_min=int((p.days[p.j]-p.days[p.i]).min()),
                    normalizer=p.normalizer, level_sd=p.market.std(),
                    close_base=float((abs(p.margins)<=2*CAP).mean()))
        controls = {}
        coeff["logistic"], controls["logistic"] = logistic_control(x, p)
        collapsed = Utility.collapsed(p)
        coeff["day_cost"], controls["day_cost"] = fit_anchor(x, p, collapsed)
        empirical = Utility.empirical(p, idx, y, baseline)
        coeff["stock_cost"], controls["stock_cost"] = fit_anchor(x, p, empirical)
        perm = np.random.default_rng(SEED+origin).permutation(len(x))
        coeff["shuffle"], controls["shuffle"] = fit_anchor(x[perm], p, empirical)
        for key in coeff:
            audit.append(dict(model=key, **diag, **controls.get(key, {})))
        return cls(origin, prior, coeff, bias, audit)

    def shifts(self, obs):
        check(obs)
        if obs.index.min()<self.origin or obs.index.max()>274:
            raise ValueError("Out of the declared historical forecast interval")
        x = transform(obs, self.prior)
        out = {}
        for name, beta in self.coefficients.items():
            out[name] = CAP*np.tanh(x@beta + (self.bias if name=="ridge" else 0))
        out["reverse"] = -out["stock_cost"]
        return pd.DataFrame(out, index=obs.index)


def fit_prefix(origin, features, keys):
    dates, y, s = aligned("early", EARLY, EARLY, origin-2, keys)
    return PairMarket.fit(origin, features.loc[EARLY:origin-2], dates, y, s)
