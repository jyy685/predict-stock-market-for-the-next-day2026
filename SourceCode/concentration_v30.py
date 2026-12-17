"""Conditional inequality of positive and negative moves in one price snapshot."""
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.optimize import linear_sum_assignment

import price_v14 as price

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
SEED, REPS, CAP = 20261230, 48, .08
KEYS = ["date_enc", "Stk_enc", "sample_id"]
RAW = ["feature001", "feature002", "feature003", "feature013", "up_lag0"]
PRICE = ["v_ret", "v_missing", "v_lag"]
BASE = ["breadth", "distance", "flat_share", "log_count"]
STAGES = ["A", "S", "C"]
INPUT = BASE + STAGES


def side(magnitude):
    """Mean, finite-sample Gini and mean of the smaller of two distinct draws."""
    x = np.asarray(magnitude, dtype=float)
    n = x.shape[-1]
    if n < 2 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Need two positive finite magnitudes per side")
    v = np.sort(x, axis=-1)
    # Type-7 quantile. Censor within each side before calculating all measures.
    h = .9 * (n - 1)
    k = int(h)
    q = v[..., k] + (h-k)*(v[..., k+1]-v[..., k])
    v = np.minimum(v, q[..., None])
    i = np.arange(1, n+1, dtype=float)
    total = v.sum(axis=-1)
    g = (v*(2*i-n-1)).sum(axis=-1)/((n-1)*total)
    m = total/n
    small = (v*(n-i)).sum(axis=-1)*2/(n*(n-1))
    np.testing.assert_allclose(small, m*(1-g), rtol=1e-11, atol=1e-13)
    return m, g, small, q


def contrasts(positive, negative):
    mp, gp, sp, cp = side(positive)
    mn, gn, sn, cn = side(negative)
    a = (np.log(mp)+np.log(mn))/2
    s = np.log(mp/mn)
    c = np.log1p(-gp)-np.log1p(-gn)
    np.testing.assert_allclose(s+c, np.log(sp/sn), rtol=0, atol=1e-11)
    return dict(mean_up=mp, mean_down=mn, gini_up=gp, gini_down=gn,
                pair_up=sp, pair_down=sn, cap_up=cp, cap_down=cn, A=a, S=s, C=c)


def shuffled(positive, negative, repeats):
    """Independent permutations per snapshot, invariant to row order, IDs and dates."""
    values = np.sort(np.r_[positive, negative])
    ticks = np.rint(values / price.TICK).astype("<i4")
    digest = blake2b(ticks.tobytes(), digest_size=16).digest()
    rng = np.random.default_rng([SEED, *np.frombuffer(digest, dtype="<u4").tolist()])
    pool = rng.permuted(np.broadcast_to(values, (repeats, len(values))), axis=1)
    u, d = pool[:, :len(positive)], pool[:, len(positive):]
    return u, d


def snapshot(frame, repeats=0):
    if set(frame) != set(PRICE) or not np.isfinite(frame[PRICE].to_numpy()).all():
        raise ValueError("Expected only finite unlabelled price fields")
    move, missing, flag = frame[PRICE].to_numpy(float).T
    if not np.isin(flag, [0., .5, 1.]).all() or not np.isin(missing, [0., 1.]).all():
        raise ValueError("Unexpected lag or missing marker")
    ticks = np.rint(move / price.TICK).astype(int)
    if (np.max(abs(ticks)) > 15000 or np.max(abs(move - ticks * price.TICK)) > 1e-8
            or (ticks[missing==1] != 0).any()):
        raise ValueError("Unexpected grid, clip or missing values")
    known = flag != .5
    unk = (missing==0) & ~known
    visible = (missing==0) & known
    clipped = visible & (abs(ticks)>=15000)
    keep = visible & ~clipped
    inconsistent = keep & ((ticks>0) != (flag==1))
    keep &= ~inconsistent
    up, down, flat = keep & (ticks>0), keep & (ticks<0), keep & (ticks==0)
    pos, neg = ticks[up]*price.TICK, -ticks[down]*price.TICK
    rates = contrasts(pos, neg)
    b = flag[known].mean()
    counts = dict(missing=int(missing.sum()), unknown=int(unk.sum()), clipped=int(clipped.sum()),
                  inconsistent=int(inconsistent.sum()), rising=len(pos), falling=len(neg), flat=int(flat.sum()))
    if sum(counts.values()) != len(frame):
        raise ValueError("Snapshot accounting error")
    fields = dict(n=len(frame), **counts, breadth=b, distance=abs(b-.5),
                  flat_share=flat.sum()/keep.sum(), log_count=np.log(len(pos)/len(neg)), **rates)
    fields["total_up"] = rates["mean_up"] * len(pos)
    fields["total_down"] = rates["mean_down"] * len(neg)
    np.testing.assert_allclose(np.log(fields["total_up"]/fields["total_down"]),
                               fields["log_count"]+rates["S"], atol=1e-12, rtol=0)
    if repeats:
        placebo = contrasts(*shuffled(pos, neg, repeats))
        null = np.column_stack([placebo["S"], placebo["C"]])
    else:
        null = np.empty((0, 2))
    return fields, null


def verify(raw, cache):
    """Rebuild price moves without labels and compare against the V14 cache."""
    if list(raw) != RAW or list(cache) != PRICE:
        raise ValueError("Wrong verification fields")
    o, h, l, r, flag = raw.to_numpy(float).T
    keep = (o!=0)&(h!=0)&(l!=0)&(r!=0)
    stats = price.estimate(o[keep], r[keep], flag[keep])
    move = price.infer(o[keep], r[keep], stats)[0]
    np.testing.assert_array_equal(cache.v_missing, ~keep)
    np.testing.assert_array_equal(cache.v_lag, np.where(flag>=0,flag,.5))
    np.testing.assert_allclose(cache.v_ret.to_numpy()[keep], move.clip(-.15,.15), rtol=0, atol=1e-8)


def history(split="Train", repeats=REPS):
    if split not in ("Train","Validation"):
        raise ValueError("Historical panels only")
    ix = np.arange(250) if split=="Train" else np.arange(250,275)
    panel = pd.read_parquet(split+".parquet", columns=KEYS+RAW+["label"], use_threads=False)
    panel = panel.sort_values(KEYS[:2]).reset_index(drop=True)
    cache = pd.read_parquet(f"outputs/v14/{split}_features.parquet", columns=KEYS+PRICE, use_threads=False)
    if (panel.sample_id.duplicated().any() or panel.duplicated(KEYS[:2]).any()
            or not panel.label.isin([0,1]).all()):
        raise ValueError("Duplicated identifiers or invalid historical labels")
    np.testing.assert_array_equal(panel.date_enc.unique(), ix)
    for key in KEYS:
        np.testing.assert_array_equal(cache[key], panel[key])
    daily, placebos = [], []
    for date, row in panel.groupby("date_enc", sort=True).indices.items():
        original, features = panel.iloc[row][RAW], cache.iloc[row][PRICE]
        verify(original, features)
        values, null = snapshot(features, repeats)
        daily.append({"date_enc":int(date), **values})
        placebos.append(null)
    x = pd.DataFrame(daily).set_index("date_enc")
    keys = panel[KEYS+["label"]].copy()
    y = keys.groupby("date_enc").label.mean().rename("rate")
    np.testing.assert_array_equal(x.index, y.index)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Nonfinite snapshot statistic")
    return x, np.stack(placebos), y, keys


def check(frame):
    if (list(frame) != INPUT or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or not np.isfinite(frame.to_numpy()).all() or len(frame)==0):
        raise ValueError("Expected a chronological unlabelled day table")


def project(z, values, slopes, scale):
    return (values - slopes[0] - z@slopes[1:])/scale


@dataclass
class Model:
    origin: int
    center: np.ndarray
    scale: np.ndarray
    projections: list
    intercept: float
    coefficients: np.ndarray

    def predict(self, frame):
        check(frame)
        if frame.index.min() < self.origin:
            raise ValueError("Forecast begins before origin")
        z = (frame[BASE].to_numpy(float)-self.center)/self.scale
        for name, (slopes, scale) in zip(STAGES, self.projections, strict=True):
            z = np.column_stack([z, project(z, frame[name].to_numpy(), slopes, scale)])
        effects = z * self.coefficients
        base = self.intercept+effects[:, :len(BASE)].sum(axis=1)
        activity, strength, concentration = effects[:, len(BASE):].T
        return pd.DataFrame(dict(raw=frame.breadth, B=base, BA=base+activity,
                                 BAS=base+activity+strength,
                                 BASC=base+activity+strength+concentration,
                                 dA=activity, dS=strength, dC=concentration,
                                 zS=z[:, -2], zC=z[:, -1]), index=frame.index)


def fit_prefix(origin, frame, target):
    """Supply only the training prefix, inclusive of origin minus two."""
    check(frame)
    if (not 10<=origin<=250 or not frame.index.equals(target.index)
            or not np.array_equal(frame.index, np.arange(origin-1))
            or not isinstance(target, pd.Series) or not target.between(0,1).all()):
        raise ValueError("Wrong training dates or target")
    b = frame[BASE].to_numpy(float)
    center, scale = b.mean(axis=0), b.std(axis=0)
    if scale.min()<1e-10:
        raise ValueError("Constant breadth control")
    z = (b-center)/scale
    projections = []
    for name in STAGES:
        v = frame[name].to_numpy(float)
        design = np.column_stack([np.ones(len(z)), z])
        slopes = np.linalg.lstsq(design, v, rcond=None)[0]
        sd = np.std(v-design@slopes)
        if sd<1e-10:
            raise ValueError("Degenerate conditional effect")
        residual = project(z, v, slopes, sd)
        np.testing.assert_allclose(design.T@residual/len(z), 0, atol=1e-9, rtol=0)
        projections.append((slopes, sd))
        z = np.column_stack([z, residual])
    intercept = target.mean()
    coef = np.linalg.solve(z.T@z + len(z)*np.eye(z.shape[1]), z.T@(target.to_numpy()-intercept))
    np.testing.assert_allclose(coef[-3:], z[:, -3:].T@(target.to_numpy()-intercept)/(2*len(z)),
                               atol=1e-10, rtol=0)
    return Model(origin, center, scale, projections, intercept, coef)


def matched_dates(inputs, z, stage):
    """One disjoint match per date at most, without outcomes or predictions."""
    check(inputs)
    if stage not in ("S","C") or not inputs.index.equals(z.index) or not np.isfinite(z).all():
        raise ValueError("Mismatched stage or standardized feature")
    limits = dict(breadth=.05, flat_share=.03, A=.25)
    if stage=="C":
        limits["S"] = .20
    high, low = inputs.loc[z>=.25], inputs.loc[z<=-.25]
    distance = np.zeros((len(high), len(low)))
    allowed = z.loc[high.index].to_numpy()[:, None] - z.loc[low.index].to_numpy()[None, :] >= .75
    gaps = {}
    for name, limit in limits.items():
        gap = abs(np.subtract.outer(high[name].to_numpy(), low[name].to_numpy()))
        allowed &= gap<=limit
        distance += gap/limit
        gaps[name] = gap
    # More expensive than the sum of all possible valid distances.
    bad = (len(inputs)+1)*(len(limits)+1)
    i, j = linear_sum_assignment(np.where(allowed, distance, bad))
    rows = []
    for a, b in zip(i, j, strict=True):
        if allowed[a,b]:
            rows.append(dict(stage=stage, high=int(high.index[a]), low=int(low.index[b]),
                             distance=distance[a,b], **{"gap_"+k:v[a,b] for k,v in gaps.items()}))
    return rows


def shift(change):
    return np.clip(2*np.asarray(change), -CAP, CAP)
