"""V19. Repeated-value grids and minimum consistent tick counts, within a single snapshot."""

from pathlib import Path

import candle_range as candle
import dispersion_v12 as dm
import features_v14 as ft
import numpy as np
import pandas as pd
import price_v14 as p
from threadpoolctl import threadpool_limits

OUT = Path("Results/V19")
CACHE = Path("outputs/v19")
TICK = ["tick_rank", "tick_log", "tick_unresolved", "relative_step", "price_impact", "single_tick"]
FLOW = ["turn_grid", "liq_grid", "turn_cost", "turn_pressure", "range_pressure"]
MARKET = {
    "turn": ["turn_iqr", "turn_mass", "turn_tail", "turn_scale"],
    "liquidity": ["liq_iqr", "liq_mass", "liq_tail", "liq_scale"],
    "pressure": ["gap_impact", "intra_impact", "range_impact", "move_impact"],
    "tick": ["step_dispersion", "step_price", "one_step", "quiet_high"],
}


def ticks(raw_open, raw_up, raw_lo, m):
    # Minimum joint integer denominator under separate close and percentage rounding precision
    spread = np.maximum(np.maximum(abs(raw_open), raw_up), raw_lo)
    n = len(m)
    allowed = spread > 1.0e-6
    idx = np.where(allowed)[0]
    den = np.zeros(n, dtype=int)
    for start in range(1, 402, 32):
        if not len(idx):
            break
        height = np.arange(start, start + 32)
        guess = height[None, :] / spread[idx, None]
        candidate = np.rint(guess)
        xx, yy = np.nonzero(
            (abs(guess - candidate) < 0.00025 * candidate + 0.002)
            & (candidate >= 10)
            & (candidate <= 20000)
        )
        d = candidate[xx, yy]
        sel = idx[xx]
        ok = np.ones(len(sel), bool)
        for x in (raw_open, raw_up, raw_lo):
            e = d * x[sel]
            ok &= abs(e - np.rint(e)) < (5e-8 * d + 1e-5)
        previous = d / (1 + m[sel])
        ok &= abs(previous - np.rint(previous)) <= 0.0000051 * previous / (1 + m[sel])
        if ok.any():
            lead = np.flatnonzero(ok)
            first = np.unique(sel[lead], return_index=True)[1]
            den[sel[lead[first]]] = d[lead[first]].astype(int)
        idx = idx[(den[idx] == 0) & (guess[:, -1] < 20000)]
    return den


def grid(x):
    z = x - x[np.argmin(abs(x))]
    step, align = p.spacing(z)
    v = (x - x.min()) / step
    if align < 0.995 or np.mean(abs(v - np.rint(v)) < 0.02) < 0.995:
        raise ValueError("Irregular trading field")
    return np.rint(v), step, align


def snapshot(g):
    if "label" in g or g.date_enc.nunique() != 1:
        raise ValueError("One snapshot without labels is required")
    keep = (g[[f"feature{i:03d}" for i in (1, 2, 3, 11, 13, 14)]] != 0).all(axis=1).to_numpy()
    o, h, l, t, r, liq, u = (
        g.loc[
            keep,
            ["feature001", "feature002", "feature003", "feature011", "feature013", "feature014", "up_lag0"],
        ]
        .to_numpy(float)
        .T
    )
    q = p.estimate(o, r, u)
    valid, hi, lo, body, *_ = candle.geometry(o, h, l)
    m, gap, intra = p.infer(o, r, q)
    a = q["a"]
    tt, dt, at = grid(t)
    ll, dl, al = grid(liq)
    den = np.zeros(len(t), dtype=int)
    den[valid] = ticks(-body * a, hi * a, lo * a, m[valid])
    resolved = den > 0
    if resolved.mean() < 0.85:
        raise ValueError("Too many unresolvable prices")
    prev = np.rint(den / (1 + m))
    width = np.zeros(len(t))
    width[valid] = (hi + lo) * a * (1 + m[valid])
    level = np.where(resolved, den, np.median(den[resolved]))
    tr = np.log1p(tt)
    lr = np.log1p(ll)
    step = np.log1p(1000.0 / level)
    shock = np.abs(m) * 1e5 / (tt + 50.0)
    price_tick = np.abs(den - prev)
    values = dict(
        tick_rank=ft.rank(level),
        tick_log=np.log(level),
        tick_unresolved=~resolved,
        relative_step=step,
        price_impact=ft.rank(shock) * step,
        single_tick=(price_tick == 1) & resolved,
        turn_grid=tr,
        liq_grid=lr,
        turn_cost=ft.rank(shock),
        turn_pressure=np.sign(m) * np.log1p(shock),
        range_pressure=np.log1p(width * 1e5 / (tt + 50.0)),
    )
    data = g[ft.KEYS].copy().reset_index(drop=True)
    for name, v in {**values, "den": den, "prev": prev}.items():
        field = np.zeros(len(g), np.float32)
        field[keep] = v
        data[name] = field
    info = dict(
        date_enc=int(g.date_enc.iloc[0]),
        n=len(g),
        valid=int(keep.sum()),
        resolved=int(resolved.sum()),
        turn_alignment=at,
        liq_alignment=al,
        turn_scale=1 / dt,
        liq_scale=1 / dl,
        turn_iqr=ft.iqr(tt),
        turn_mass=np.median(tt),
        turn_tail=np.quantile(tt, 0.9),
        liq_iqr=ft.iqr(ll),
        liq_mass=np.median(ll),
        liq_tail=np.quantile(ll, 0.9),
        gap_impact=np.median(abs(gap) * 1e5 / (tt + 50.0)),
        intra_impact=np.median(abs(intra) * 1e5 / (tt + 50.0)),
        range_impact=np.median(width * 1e5 / (tt + 50.0)),
        move_impact=np.median(shock),
        step_dispersion=ft.iqr(step),
        step_price=np.median(level),
        one_step=np.mean((price_tick == 1) & resolved),
        quiet_high=np.mean((price_tick <= 1) & (level > np.median(level))),
    )
    return data, info


def compare(x):
    # Training-only audit, never exposed to the model.
    if x.date_enc.max() > 249:
        raise ValueError("Check on Train only")
    y = x.sort_values(["Stk_enc", "date_enc"]).copy()
    y["last"] = y.groupby("Stk_enc").den.shift()
    ok = (y["last"] > 0) & (y.prev > 0) & (y.groupby("Stk_enc").date_enc.diff() == 1)
    y = y[ok].sort_values(["date_enc", "Stk_enc"])
    z = []
    rng = np.random.default_rng(dm.SEED)
    for d, b in y.groupby("date_enc"):
        left = b["last"].to_numpy()
        right = b.prev.to_numpy()
        ratio = left / right
        z.append(
            dict(
                date_enc=int(d),
                n=len(b),
                hits=int((left == right).sum()),
                doubled=int(np.isin(ratio, [2.0, 0.5]).sum()),
                permuted=int((rng.permutation(left) == right).sum()),
            )
        )
    return pd.DataFrame(z)


def build():
    CACHE.mkdir(exist_ok=True, parents=True)
    for split in ("Train", "Validation"):
        raw = p.raw(split)
        rows, day = [], []
        for d, g in raw.groupby("date_enc"):
            try:
                x, stats = snapshot(g)
            except ValueError as exc:
                raise ValueError(f"Check {d}") from exc
            rows.append(x)
            day.append(stats)
        x = pd.concat(rows, ignore_index=True)
        daily = pd.DataFrame(day).set_index("date_enc")
        np.testing.assert_array_equal(x.sample_id, raw.sample_id)
        if split == "Train":
            audit = compare(x)
            dm.save_csv(audit, "grid_audit.csv", OUT)
            print("Audit", audit.sum().to_dict(), flush=True)
        print(split, daily[["n", "valid", "resolved"]].sum().to_dict(), flush=True)
        x.drop(columns=["den", "prev"]).to_parquet(CACHE / (split + "_node.parquet"), index=False)
        daily.to_parquet(CACHE / (split + "_daily.parquet"))
        dm.save_csv(daily, split + "_grid.csv", OUT, index=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        build()
