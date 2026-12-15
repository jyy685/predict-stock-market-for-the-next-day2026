"""Stock and market features inferred from the visible snapshot only."""

import candle_range as candle
import dispersion_v12 as dm
import numpy as np
import pandas as pd
import price_v14 as price
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

SHAPE = ["v_location", "v_body", "v_upper", "v_lower", "v_range_rank", "v_flat", "v_missing"]
ORDER = ["v_gap_rank", "v_intra_rank", "v_gap_up", "v_gap_down", "v_reversal", "v_close_limit"]
LEVEL = [
    "v_ret",
    "v_gap",
    "v_intra",
    "v_range",
    "v_absgap",
    "v_excursion",
    "v_limit_up",
    "v_limit_lo",
    "v_pullback",
    "v_bounce",
]
FLOW = ["v_liq_rank", "v_tilt", "v_gap_active", "v_ret_active", "v_tail_turn"]
FRESH = ["v_lag", "v_lagmean", "v_lagmiss", "v_size", "v_turn", "v_change_rank"]
STATE = ["today", "week", "distance", "swing"]
DAY_GROUPS = {
    "gap": ["gap", "imbalance", "flat_share", "gap_iqr"],
    "intra": ["intra", "body_positive", "breadth_shift", "day_range"],
    "actual": ["move", "scale", "absolute", "real_iqr"],
    "tails": ["large_rise", "large_fall", "limit_diff", "tail_gap"],
    "turn": ["gap_reversal", "open_rally", "pump_fade", "recovery"],
}
ALL_DAY = [item for group in DAY_GROUPS.values() for item in group]
KEYS = ["sample_id", "date_enc", "Stk_enc"]


def rank(x):
    return (rankdata(x) - 0.5) / len(x)


def iqr(x):
    return np.ptp(np.quantile(x, [0.25, 0.75]))


def snapshot(g):
    if "label" in g or g.date_enc.nunique() != 1 or g.Stk_enc.duplicated().any():
        raise ValueError("Feature extraction requires one unique label-free snapshot")
    o, h, l, t, s, r, liq = g[[f"feature{i:03d}" for i in (1, 2, 3, 11, 12, 13, 14)]].to_numpy(float).T
    lag = g[[f"up_lag{k}" for k in range(5)]].to_numpy(float)
    known = lag >= 0
    up = lag == 1
    breadth = up.sum(axis=0) / known.sum(axis=0).clip(1)
    mean = up.sum(axis=1) / known.sum(axis=1).clip(1)
    keep = (o != 0) & (r != 0) & (h != 0) & (l != 0)
    if not np.all(np.isfinite(g[price.INPUTS[3:]].to_numpy())) or keep.sum() < 0.90 * len(g):
        raise ValueError("Unexpected missing data")
    o, h, l, r, t, s, liq = [x[keep] for x in (o, h, l, r, t, s, liq)]
    q = price.estimate(o, r, lag[keep, 0])
    m, gap, intra = price.infer(o, r, q)
    valid, hi, lo, body, upper, lower, checks = candle.geometry(o, h, l)
    if not np.allclose(body, q["o0"] - o[valid], atol=1e-5):
        raise ValueError("Price anchors disagree")
    # Translate geometry back from units of the open-price ratio.
    size = rank(s)
    turn = rank(t)
    liquid = rank(liq)
    total = hi + lo

    def full(v):
        out = np.zeros(len(valid))
        out[valid] = v
        return out

    loc = full((lo - hi) / total)
    body_part = full(body / total)
    width = full(total) * q["a"] * (1 + m)
    hi_rel = full(hi) * q["a"] * (1 + m)
    lo_rel = full(lo) * q["a"] * (1 + m)
    limit_u = (m > 0.095) & (hi_rel < 1e-6)
    limit_d = (m < -0.095) & (lo_rel < 1e-6)
    rise = gap > 6e-6
    fall = gap < -6e-6
    reversal = (fall & (intra > 0)).astype(float) - (rise & (intra < 0))
    all_features = {
        "v_location": loc,
        "v_body": body_part,
        "v_upper": full(upper / total),
        "v_lower": full(lower / total),
        "v_range_rank": rank(width),
        "v_flat": ~valid,
        "v_gap_rank": rank(gap),
        "v_intra_rank": rank(intra),
        "v_gap_up": rise,
        "v_gap_down": fall,
        "v_reversal": reversal,
        "v_close_limit": limit_u.astype(float) - limit_d,
        "v_ret": np.clip(m, -0.15, 0.15),
        "v_gap": np.clip(gap, -0.15, 0.15),
        "v_intra": np.clip(intra, -0.15, 0.15),
        "v_range": width.clip(0, 0.3),
        "v_absgap": abs(gap).clip(0, 0.15),
        "v_excursion": (abs(gap) + abs(intra) - abs(m)).clip(0, 0.3),
        "v_limit_up": limit_u,
        "v_limit_lo": limit_d,
        "v_pullback": hi_rel.clip(0, 0.3),
        "v_bounce": lo_rel.clip(0, 0.3),
        "v_liq_rank": liquid,
        "v_tilt": turn - liquid,
        "v_gap_active": (turn - 0.5) * gap.clip(-0.15, 0.15),
        "v_ret_active": (turn - 0.5) * m.clip(-0.15, 0.15),
        "v_tail_turn": (turn - 0.5) * loc,
        "v_size": size,
        "v_turn": turn,
        "v_change_rank": rank(m),
    }
    node = g[KEYS].copy().reset_index(drop=True)
    for name, values in all_features.items():
        column = np.zeros(len(g), np.float32)
        column[keep] = values
        node[name] = column
    node["v_missing"] = (~keep).astype(np.float32)
    node["v_lag"] = np.where(known[:, 0], lag[:, 0], 0.5).astype(np.float32)
    node["v_lagmean"] = np.where(known.any(axis=1), mean, 0.5).astype(np.float32)
    node["v_lagmiss"] = (1 - known.mean(axis=1)).astype(np.float32)
    daily = dict(
        date_enc=int(g.date_enc.iloc[0]),
        today=breadth[0],
        week=breadth.mean(),
        distance=abs(breadth[0] - 0.5),
        swing=abs(breadth - 0.5).mean(),
        gap=np.median(gap),
        imbalance=rise.mean() - fall.mean(),
        flat_share=np.mean(~(rise | fall)),
        gap_iqr=iqr(gap),
        intra=np.median(intra),
        body_positive=np.mean(intra > 0),
        breadth_shift=breadth[0] - rise.mean(),
        day_range=np.median(width),
        move=np.median(m),
        scale=q["c"],
        absolute=np.median(abs(m)),
        real_iqr=iqr(m),
        large_rise=np.mean(m > 0.05),
        large_fall=np.mean(m < -0.05),
        limit_diff=limit_u.mean() - limit_d.mean(),
        tail_gap=np.mean(abs(gap) > 0.02),
        gap_reversal=np.mean(reversal != 0),
        open_rally=np.mean(rise & (intra > 0)),
        pump_fade=np.mean(rise & (m < 0)),
        recovery=np.mean(fall & (m > 0)),
        missing=int((~keep).sum()),
        anchors=q["anchors"],
        calibration=q["method"],
        invalid=checks["invalid_count"],
    )
    if set(node) - set(KEYS) != set(SHAPE + ORDER + LEVEL + FLOW + FRESH):
        raise AssertionError("Unexpected stock variables")
    return node, daily


def extract(split):
    raw = price.raw(split)
    rows, daily = [], []
    for d, g in raw.groupby("date_enc"):
        try:
            stocks, day = snapshot(g)
        except (AssertionError, ValueError) as exc:
            raise ValueError(f"Check price snapshot {d}") from exc
        rows.append(stocks)
        daily.append(day)
    x = pd.concat(rows, ignore_index=True)
    m = pd.DataFrame(daily).set_index("date_enc")
    np.testing.assert_array_equal(raw.sample_id, x.sample_id)
    if (
        not np.isfinite(x[SHAPE + ORDER + LEVEL + FLOW + FRESH]).all().all()
        or not np.isfinite(m[STATE + ALL_DAY]).all().all()
    ):
        raise ValueError("Missing feature")
    return x, m


def build():
    price.CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("Train", "Validation"):
        x, m = extract(split)
        print(split, len(x), len(m), m[["missing", "invalid"]].sum().to_dict(), flush=True)
        x.to_parquet(price.CACHE / (split + "_features.parquet"), index=False)
        m.to_parquet(price.CACHE / (split + "_market.parquet"))
        dm.save_csv(m, "daily_" + split + ".csv", price.OUT, index=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        build()
