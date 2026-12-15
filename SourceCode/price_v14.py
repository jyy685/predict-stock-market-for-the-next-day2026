"""V14. Identify same-day dimensionless price ratios using cross-sectional constraints.
The estimator sees neither next-day labels nor any other snapshot.
"""

from pathlib import Path

import dispersion_v12 as dm
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path("Results/V14")
CACHE = Path("outputs/v14")
TICK = 1e-5
INPUTS = [
    "date_enc",
    "Stk_enc",
    "sample_id",
    *[f"feature{k:03d}" for k in (1, 2, 3, 11, 12, 13, 14)],
    *[f"up_lag{i}" for i in range(5)],
]


def mode(x):
    v, n = np.unique(x, return_counts=True)
    return float(v[n.argmax()])


def spacing(x):
    """Refine recurring lattice spacing using approximate integer multiples."""
    gaps = np.diff(np.unique(x))
    if len(gaps) < 100 or not np.isfinite(x).all():
        raise ValueError("Insufficient distinct finite observations")
    start = np.quantile(gaps, 0.05)
    if start <= 0:
        raise ValueError("No spacing")
    dx = start
    for factor in (3, 10, 40, 100, 300):
        small = gaps[gaps < factor * dx]
        ticks = np.rint(small / dx)
        dx = np.dot(small, ticks) / np.dot(ticks, ticks)
    for tol in (0.35, 0.1, 0.05, 0.01):
        k = np.rint(x / dx)
        good = (abs(x / dx - k) < tol) & (k != 0) & (abs(x) < 3)
        if good.sum() < 100:
            raise ValueError("Sparse lattice")
        dx = np.dot(x[good], k[good]) / np.dot(k[good], k[good])
    residual = abs(x / dx - np.rint(x / dx))
    return dx, float((residual < 0.01).mean())


def line(o, r):
    """Independent scale from the repeated flat-opening relation, without TICK."""
    good = (abs(o) > 0.05) & (abs(r) > 0.05) & (o * r < 0)
    z = r[good]
    opened = o[good]
    ratio = -z / opened
    valid = (ratio > 0.18) & (ratio < 2.5)
    z, ratio, opened = z[valid], ratio[valid], opened[valid]
    best = (0, 0.0, 0.0)
    for slope in np.arange(0.003, 0.125, 0.0005):
        bins = np.rint((ratio - slope * z) / 0.0009).astype(int)
        positive = bins[bins > 0]
        if len(positive) == 0:
            continue
        hist = np.bincount(positive)
        i = hist.argmax()
        best = max(best, (hist[i], slope, i * 0.0009))
    _count, a, b = best
    for width in (0.00125, 0.00075):
        ok = abs(ratio - b - a * z) < width
        if ok.sum() < 12:
            raise ValueError("No independent flat-open anchor")
        a, b = np.polyfit(z[ok], ratio[ok], 1)
    for tol in (8e-5, 2e-5, 8e-6, 6e-6):
        gap = (1 + z * (a / b)) * (1 + opened * a) - 1
        ok = abs(gap) < tol
        if ok.sum() < 12:
            raise ValueError("Insufficient flat opens")
        a, b = np.polyfit(z[ok], ratio[ok], 1, w=abs(opened[ok]))
    return float(a), float(a / b), int(ok.sum())


def fraction_scale(o, r):
    """Fallback when very few stocks opened flat.
    Vote for scale using repeated ratios k/n, then check candidate closes
    against previous closes on the same integer grid. Only same-day data.
    """
    v, n = np.unique(abs(o[o != 0]), return_counts=True)
    repeated = v[n >= 2]
    ratios = 1.0 / np.outer(repeated, np.arange(2, 300))
    proposals = ratios[(ratios > 0.003) & (ratios < 0.125)]
    code = np.rint(np.log(proposals) * 1.0e5).astype(int)
    unique, n = np.unique(code, return_counts=True)
    ix = np.argsort(-n)[:10]
    active = (abs(o) > 0.25) & (abs(r) > 0.001)
    z, ret = o[active], r[active]
    heights = np.arange(1, 180)[None, :] / np.abs(z[:, None])
    stats = []
    for c in unique[ix]:
        a = np.median(proposals[code == c])
        close = heights / a
        nearest = np.rint(close)
        previous = nearest / (1 + ret[:, None])
        ok = (
            (nearest > 1)
            & (nearest < 3500)
            & (abs(close - nearest) < 0.005)
            & (abs(previous - np.rint(previous)) < 0.0000052 * previous / (1 + ret[:, None]))
        )
        votes = ok.any(axis=1).sum()
        stats.append((votes, a))
    if len(stats) < 2:
        raise ValueError("No repeated ratio proposals")
    stats.sort(reverse=True)
    wins, a = stats[0]
    if wins < 0.35 * len(z) or wins < 1.02 * stats[1][0]:
        raise ValueError("Ambiguous fraction scale")
    return float(a)


def estimate(open_z, return_z, flag):
    # The upper end of known non-rises is more reliable than the mode in a panic.
    if np.sum(flag == 0) < 1:
        raise ValueError("No non-rise anchor")
    o0, r0 = mode(open_z), float(max(return_z[flag == 0]))
    o, r = open_z - o0, return_z - r0
    dx, align = spacing(r)
    c = TICK / dx
    change = np.round(r / dx) * TICK
    regressor = o * (1.0 + change)
    good = (abs(o) > 0.10) & (abs(r) > 0.05) & (o * r < 0)
    guess = -change[good] / regressor[good]
    guess = guess[(guess > 0.001) & (guess < 0.20)]
    method = "open"
    inside = np.zeros(len(o), dtype=bool)
    if len(guess) >= 30:
        a = mode(np.rint(guess * 10000)) / 10000
        for tol in (2e-4, 4.0e-5, 1.0e-5, 6.0e-6):
            inside = good & (abs(change + a * regressor) < tol)
            if inside.sum() < 20:
                break
            v = regressor[inside]
            a = -np.dot(v, change[inside]) / np.dot(v, v)
    if len(guess) < 30 or inside.sum() < max(20, 0.035 * len(o)):
        a = fraction_scale(o, change)
        inside = good & (abs(change + a * regressor) < 6e-6)
        method = "fractions"
    # Within the narrow flat-opening fit, repeated exact rational ratios remove
    # the residual rounding noise of the change column.
    values, counts = np.unique(abs(o[o != 0]), return_counts=True)
    repeated = values[(counts >= 2) & (values > 0.12)]
    denom = np.rint(1.0 / (a * repeated))
    proposal = np.full(len(repeated), np.inf)
    np.divide(1.0, repeated * denom, out=proposal, where=denom > 0)
    close = abs(proposal / a - 1) < 0.0001
    if close.sum() >= 6:
        a = np.median(proposal[close])
        inside = good & (abs(change + a * regressor) < 6e-6)
    if not (0.0005 < a < 0.2 and 0.0005 < c < 0.2 and align > 0.95):
        raise ValueError(f"Scale not identified: a={a}, c={c}, aligned={align}")
    return dict(
        o0=o0,
        r0=r0,
        a=float(a),
        c=float(c),
        spacing=dx,
        aligned=align,
        anchors=int(inside.sum()),
        method=method,
    )


def infer(o, r, params):
    scaled = (r - params["r0"]) / params["spacing"]
    # Numeric distance to the grid is checked, and not used to choose either outcome.
    move = np.rint(scaled) * TICK
    ratio = params["a"] * (o - params["o0"])
    gap = (1 + move) * (1 + ratio) - 1
    intra = 1 / (1 + ratio) - 1
    return move, gap, intra


def audit_snapshot(g, d):
    if "label" in g:
        raise ValueError("No outcomes in reconstruction")
    o, r = g[["feature001", "feature013"]].to_numpy(float).T
    active = (o != 0) & (r != 0) & np.isfinite(o) & np.isfinite(r)
    o, r, flag = o[active], r[active], g.up_lag0.to_numpy()[active]
    gen = np.random.default_rng(20261215 + int(d))
    x, y = np.array_split(gen.permutation(len(o)), 2)
    full = estimate(o, r, flag)
    half = estimate(o[x], r[x], flag[x])
    try:
        a1, c1, anchors = line(o[x] - half["o0"], r[x] - half["r0"])
    except ValueError:
        if half["method"] == "open":
            raise
        a1, c1, anchors = np.nan, np.nan, 0
    # Hold out the stock identities as well as the values used to locate both anchors.
    oo, rr = o[y], r[y]
    test = (abs(rr - half["r0"]) > 0.05) & (abs(oo - half["o0"]) > 0.05)
    oo, rr = oo[test], rr[test]
    _, gap, _ = infer(oo, rr, half)
    _, gap_null, _ = infer(oo[gen.permutation(len(oo))], rr, half)
    align = abs((rr - half["r0"]) / half["spacing"] - np.rint((rr - half["r0"]) / half["spacing"]))
    return dict(
        date_enc=int(d),
        n=len(o),
        observations=len(g),
        **full,
        hough_a=a1,
        hough_c=c1,
        hough_anchors=anchors,
        c_error=abs(c1 / half["c"] - 1),
        a_error=abs(a1 / half["a"] - 1),
        quantum=half["spacing"] * c1,
        half_relative=abs(half["c"] / full["c"] - 1),
        half_a_error=abs(half["a"] / full["a"] - 1),
        half_method=half["method"],
        mode_changed=int(mode(r) != full["r0"]),
        heldout=len(rr),
        grid_heldout=int((align < 0.01).sum()),
        hits=int((abs(gap) < 6e-6).sum()),
        null=int((abs(gap_null) < 6e-6).sum()),
    )


def raw(split):
    return (
        pd.read_parquet(split + ".parquet", columns=INPUTS)
        .sort_values(["date_enc", "Stk_enc"])
        .reset_index(drop=True)
    )


def audit(split):
    df = raw(split)
    rows = []
    for d, g in df.groupby("date_enc"):
        try:
            rows.append(audit_snapshot(g, d))
        except ValueError as err:
            print(split, d, err)
            raise
    t = pd.DataFrame(rows)
    print(split, "historical scale checks", flush=True)
    print(
        t[["c", "a", "aligned", "c_error", "a_error", "quantum", "half_relative", "hits", "null"]]
        .quantile([0, 0.05, 0.5, 0.95, 1])
        .to_string()
    )
    print(t[["n", "heldout", "grid_heldout", "hits", "null"]].sum())
    dm.save_csv(t, f"anchors_{split}.csv", OUT)
    return t


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        audit("Train")
        audit("Validation")
