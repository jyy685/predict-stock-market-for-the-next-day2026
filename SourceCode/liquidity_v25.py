"""V25. Diagnose how standardized daily moments affect the old liquidity term."""

from pathlib import Path

import dispersion_v12 as dm
import grid_v19 as grid
import numpy as np
import pandas as pd
import price_v14 as p
from scipy.stats import rankdata

FIELDS = [f"feature{i:03d}" for i in (1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14)]
COLS = dm.CORE + ("liq_iqr", "liq_grid_iqr", "impact")
OUT = Path("Results/V25")
CACHE = Path("outputs/v25")
RECORD = Path("experiments/liquidity_v25.json")


def moments(data):
    if "label" in data or data.date_enc.nunique() != 1:
        raise ValueError("One predictor snapshot required")
    z = data[FIELDS].to_numpy(float)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite entries")
    n = (z != 0).sum(0)
    u = z.sum(axis=0)
    q = (z * z).sum(0) - n
    covered = (abs(u) < 0.001) & (abs(q) < 0.002)
    one = abs(q + u * u - 1) < 0.002
    return dict(
        date_enc=int(data.date_enc.iloc[0]),
        n=len(data),
        complete=int(covered.sum()),
        consistent=bool(covered.all()),
        single_like=int(one.sum()),
        liq_valid=int(n[-1]),
        liq_sum=u[-1],
        liq_energy=q[-1],
        liq_sd=float(z[:, -1].std(ddof=1)),
        implied=float(np.sqrt(n[-1] / (len(data) - 1))),
        **{"q_" + col: v for col, v in zip(FIELDS[:-1], q[:-1], strict=True)},
    )


def bucket(x, n=5):
    return np.floor(n * (rankdata(x) - 0.5) / len(x)).astype(int)


def cost_gap(cap, liquidity, turn, change):
    # A turnover bucket is an increment above this snapshot's observed floor.
    # Centering within comparable peers removes the unknown unit.
    charge = np.log((abs(change) * 1.0e5 + 1) / (turn + 50))
    size = bucket(cap)
    groups = 5 * size + bucket(liquidity)
    anchor = np.zeros(25)
    for tag in np.unique(groups):
        anchor[tag] = np.median(charge[groups == tag])
    z = charge - anchor[groups]
    common = []
    for k in range(5):
        x = z[(size == k) & (change > 0)]
        y = z[(size == k) & (change < 0)]
        if min(len(x), len(y)) >= 10:
            common.append(np.median(x) - np.median(y))
    return (float(np.mean(common)) if common else 0.0), len(common)


def extra(g):
    if "label" in g or g.date_enc.nunique() != 1:
        raise ValueError("Unexpected outcomes or more than one snapshot")
    cols = ["feature011", "feature012", "feature013", "feature014"]
    active = (g[cols] != 0).all(axis=1)
    t, cap, r, liq, u = g.loc[active, cols + ["up_lag0"]].to_numpy(float).T
    ret = r - np.max(r[u == 0])
    dx, align = p.spacing(ret)
    if align < 0.995:
        raise ValueError("Unresolved return field")
    ret = np.rint(ret / dx) * p.TICK
    turn = grid.grid(t)[0]
    l = grid.grid(liq)[0]
    imbalance, n = cost_gap(cap, l, turn, ret)
    return dict(
        date_enc=int(g.date_enc.iloc[0]),
        liq_grid_iqr=np.ptp(np.quantile(l, [0.25, 0.75])),
        impact=imbalance,
        impact_groups=n,
    )


def data(validation=False):
    splits = ["Train"] + (["Validation"] if validation else [])
    raw = pd.concat(
        [
            pd.read_parquet(s + ".parquet", columns=["date_enc", "Stk_enc", "up_lag0", *FIELDS])
            for s in splits
        ],
        ignore_index=True,
    ).sort_values(["date_enc", "Stk_enc"])
    checks = []
    more = []
    for _, g in raw.groupby("date_enc"):
        checks.append(moments(g))
        more.append(extra(g))
    diagnostics = pd.DataFrame(checks).set_index("date_enc")
    context = pd.DataFrame(more).set_index("date_enc")
    day = dm.table(validation)
    np.testing.assert_array_equal(diagnostics.index, day.index)
    np.testing.assert_array_equal(diagnostics.n, day.n)
    np.testing.assert_allclose(diagnostics.liq_sd, day.sd64, atol=1e-11, rtol=0)
    # The audit variables are deliberately excluded from the prediction frame.
    forecasts = day[[*dm.CORE, "liq_iqr"]].join(context)
    if not np.isfinite(forecasts).all().all():
        raise ValueError("Missing feature")
    audit = diagnostics.join(context).join(day[["rate", "breadth", "base_liq_sd"]])
    return forecasts[list(COLS)], audit


def predict(history, obs):
    if (
        history.index.max() > min(249, obs.index.min() - 2)
        or tuple(history) != COLS
        or tuple(obs) != COLS
        or not history.index.is_unique
        or not obs.index.is_unique
    ):
        raise ValueError("Unplanned columns or overlapping dates")
    z = {key: dm.empirical(obs[key], history[key], midpoint=key not in dm.CORE) for key in COLS}
    a, b, c = (z[k] for k in dm.CORE)
    ab = 0.5 * (a + b)
    alternatives = {
        "reduce": -c / 6,
        "remove": -c / 3,
        "to_iqr": (z["liq_iqr"] - c) / 6,
        "to_grid": (z["liq_grid_iqr"] - c) / 6,
        "to_others": (ab - c) / 6,
        "to_impact": (z["impact"] - c) / 6,
        "to_exhaustion": (-z["impact"] - c) / 6,
    }
    fresh = {"only_three": (a + b + c) / 3, "only_two": ab, "only_liq": c, "only_impact": z["impact"]}
    return alternatives, fresh
