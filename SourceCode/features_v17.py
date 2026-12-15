"""V17. Day snapshots derived solely from the two named historical panels."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

RESULT = Path("Results/V17")
CACHE = Path("outputs/v17")
MANIFEST = Path("experiments/analogue_v17.json")
PERIODS = {"100": (100, 100, 149), "150": (150, 150, 199), "200": (200, 200, 249),
           "frozen": (100, 150, 249), "validation": (250, 250, 274)}
ROLL = ("100", "150", "200")
SEED = 2026121517
LAGS = [f"up_lag{k}" for k in range(5)]
RAW = ["feature001", "feature002", "feature003", "feature011", "feature012",
       "feature013", "feature014"]
KEYS = ["sample_id", "date_enc", "label"]
SNAP = LAGS + RAW
TARGET = {"n", "positives", "rate", "label", "date_enc", "sample_id", "Stk_enc"}
PATH = ["breadth", "b1", "b2", "b3", "b4", "jump", "pulse", "slope", "accel"]
TRANS = ["phi_now", "phi_avg", "phi_low", "phi_sd", "coherence", "path_sd"]
SHAPE = ["chg_iqr", "turn_iqr", "liq_iqr", "body_iqr", "chg_tail", "asym",
         "turn_return", "size_return", "body_return", "close_pressure"]
MIRROR = ["asym", "turn_return", "size_return", "close_pressure"]
VISIBLE = PATH + TRANS + SHAPE + ["mean5", "mean_abs", "missing", "abs_today"]


def save(df, name, index=False):
    RESULT.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT / name, index=index, float_format="%.10f", lineterminator="\n")


def corr(a, b):
    x, y = a - a.mean(), b - b.mean()
    return float((x @ y) / max(np.sqrt((x @ x) * (y @ y)), 1e-10))


def day_features(x):
    """One independent snapshot. Anonymous identifiers and labels are forbidden."""
    if set(x.columns) != set(SNAP):
        raise ValueError("Unexpected snapshot columns")
    f = x[LAGS].to_numpy(float)
    if not np.isin(f, [-1, 0, 1]).all():
        raise ValueError("Unexpected direction flag")
    valid = f >= 0
    if not valid.any(axis=0).all():
        raise ValueError("Empty historical direction")
    b = (f == 1).sum(0) / valid.sum(0)
    phi = []
    for k in range(4):
        ok = valid[:, k] & valid[:, k + 1]
        phi.append(corr(f[ok, k], f[ok, k + 1]))
    phi = np.asarray(phi)
    z = b - .5
    products = z[:-1] * z[1:]
    o, h, low, turn, size, ret, liq = x[RAW].to_numpy(float).T
    if not np.isfinite(x[RAW].to_numpy()).all():
        raise ValueError("Nonfinite market input")
    q = np.quantile(np.column_stack([ret, turn, liq, o]), [.05, .25, .50, .75, .95], axis=0)
    widths = q[3] - q[1]
    r5, _, r50, _, r95 = q[:, 0]
    rr, tr, sr, br = rankdata(np.array([ret, turn, size, -o]), axis=1)
    # H/C is smallest and L/C largest on closes at the daily high/low.
    good = (h != 0.) & (low != 0.)
    pressure = np.mean(h[good] == h[good].min()) - np.mean(low[good] == low[good].max())
    return dict(breadth=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], jump=b[0]-b[1],
                pulse=b[0]-b[1:].mean(), slope=b @ np.arange(2, -3, -1) / 10.,
                accel=b[0]-2*b[1]+b[2], mean5=b.mean(), mean_abs=abs(z).mean(),
                abs_today=abs(z[0]), missing=1-valid[:, 0].mean(), path_sd=z.std(),
                phi_now=phi[0], phi_avg=phi.mean(), phi_low=phi.min(), phi_sd=phi.std(),
                coherence=products.sum()/(np.abs(products).sum()+.04),
                chg_iqr=widths[0], turn_iqr=widths[1], liq_iqr=widths[2], body_iqr=widths[3],
                chg_tail=(r95-r5)/max(widths[0], 1e-8),
                asym=(r95+r5-2*r50)/max(r95-r5, 1e-8), turn_return=corr(tr, rr),
                size_return=corr(sr, rr), body_return=corr(br, rr), close_pressure=pressure)


def load(validation, save_cache=True):
    """Read only Train and optionally Validation. Keep outcomes out of the feature builder."""
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    splits = [("Train", 0, 249, 794935)]
    if validation:
        splits.append(("Validation", 250, 274, 79904))
    rows, ids = [], []
    for split, start, end, length in splits:
        frame = pq.read_table(split + ".parquet", columns=KEYS + SNAP,
                              use_threads=False).to_pandas(use_threads=False)
        if len(frame) != length or set(frame.date_enc) != set(range(start, end+1)):
            raise ValueError("Historical coverage mismatch")
        if frame.sample_id.duplicated().any() or not frame.label.isin([0, 1]).all():
            raise ValueError("Invalid keys or outcomes")
        for date, g in frame.groupby("date_enc", sort=True):
            if len(rows) == 0:
                v = day_features(g[SNAP])
                w = day_features(g[SNAP].sample(frac=1, random_state=SEED))
                np.testing.assert_allclose(list(v.values()), list(w.values()), rtol=0, atol=1e-12)
            rows.append(dict(date_enc=int(date), **day_features(g[SNAP]), n=len(g),
                             positives=int(g.label.sum()), rate=g.label.mean()))
        ids.append(frame[KEYS].copy())
        del frame
    panel = pd.concat(ids, ignore_index=True).set_index("sample_id", verify_integrity=True)
    data = pd.DataFrame(rows).set_index("date_enc")
    np.testing.assert_array_equal(data.index, np.arange(275 if validation else 250))
    if not np.isfinite(data.to_numpy()).all() or (data.positives <= 0).any() or (data.positives >= data.n).any():
        raise ValueError("Unusable daily aggregates")
    np.testing.assert_equal(set(data.columns), set(VISIBLE) | {"n","positives","rate"})
    if save_cache:
        data.to_csv(CACHE / "daily.csv", float_format="%.15g", lineterminator="\n")
    return data, panel


def v12_scores(key, data, panel):
    """Reconcile snapshots to the keyed parent of the V12 arrays, then reproduce its scores."""
    from width_v13 import historical

    origin, a, b = PERIODS[key]
    source = pd.read_parquet(f"outputs/v10/baseline_{origin}.parquet",
                             columns=KEYS + ["v6c_trend"],
                             filters=[("date_enc", ">=", a), ("date_enc", "<=", b)])
    if source.sample_id.duplicated().any() or len(source) != int(data.loc[a:b, "n"].sum()):
        raise ValueError("Invalid baseline row keys")
    raw = panel.loc[source.sample_id]
    for col in ("date_enc", "label"):
        np.testing.assert_array_equal(raw[col].to_numpy(), source[col].to_numpy())
    with np.load(f"outputs/v12/experts_{origin}.npz") as f:
        mask = (f["date"] >= a) & (f["date"] <= b)
        np.testing.assert_array_equal(source.v6c_trend, f["base"][mask])
    x, s, dates, y = historical(origin, a, b, data[["breadth", "n", "positives"]])
    np.testing.assert_array_equal(source.label, y)
    np.testing.assert_array_equal(source.date_enc, dates)
    return s, dates, y, x.market.to_numpy()
