"""Is the legacy intraday ranking still helping after the V19 feature change?"""

from pathlib import Path

import dispersion_v12 as dm
import export_v21 as old
import gates_v12 as mix
import hurdle_v29 as grid
import lightgbm as lgb
import model_v14 as price
import numpy as np
import pandas as pd
import stock_v12 as stock
import tilt_v21 as tilt
from scipy.special import expit

OUT = Path("Results/V31")
CACHE = Path("outputs/v31")
RECORD = Path("experiments/legacy_v31.json")
INPUTS = old.COLS
MAIN = "new_network"


def standardized(base, core, ids):
    """Recover the new unit vector from an equal-weight *normalized* mixture; diagnostic only."""
    x = stock.unit(base, ids)
    y = stock.unit(core, ids)
    dot = stock.center(x * y, ids)[0]
    if np.any(dot <= 1e-8):
        raise ValueError("Undefined equal-weight mixture")
    return 2 * dot[ids] * y - x


def groups(base, up, down, pooled, ids):
    if not (len(base) == len(up) == len(down) == len(pooled) == len(ids)):
        raise ValueError("Different observation counts")
    mu = stock.center(base, ids)[0]
    u, v, g = (stock.unit(a, ids) for a in [up, down, pooled])
    q = expit(mu)

    def combine(share, w):
        return mix.mix(base, u, v, w, ids, alpha=share)

    both = combine(1.0, q)
    legacy = combine(0.5, q)
    np.testing.assert_allclose(standardized(base, legacy, ids), stock.unit(both, ids), atol=1e-8, rtol=0)
    return {
        "replay": legacy,
        MAIN: both,
        "legacy25": combine(0.75, q),
        "fixed": combine(1.0, np.full_like(q, 0.5)),
        "pooled": mix.mix(base, g, g, q, ids, alpha=1.0),
        "pooled_half": mix.mix(both, g, g, q, ids, alpha=0.5),
    }


def new_scores(past, obs, base, origin, raw_past, raw_obs, persistence, context):
    price.guard(past, obs, origin)
    if {"rate", "label", "positives"}.intersection(
        set(raw_past) | set(raw_obs) | set(persistence) | set(context)
    ):
        raise ValueError("No response information in context")
    if not np.isfinite(base).all() or len(base) != len(obs):
        raise ValueError("Incorrect reference")
    for d, e in [(past, raw_past), (obs, raw_obs)]:
        for name in ("date_enc", "sample_id", "Stk_enc"):
            np.testing.assert_array_equal(d[name], e[name])
    ids = np.unique(obs.date_enc, return_inverse=True)[1]
    up, down = price.experts(past, obs, origin, INPUTS)
    global_model = lgb.LGBMClassifier(**stock.SETTINGS)
    global_model.fit(past[INPUTS], past.label, sample_weight=stock.weights(past))
    pooled = global_model.predict_proba(obs[INPUTS], raw_score=True)
    cores = groups(base, up, down, pooled, ids)
    fit = tilt.build_fit(raw_past, persistence)
    scores = {name: tilt.apply(fit, raw_obs, context, core) for name, core in cores.items()}
    scores["new_plain"] = cores[MAIN]
    return scores, cores["replay"]


def inputs(validation=False):
    splits = ["Train"] + (["Validation"] if validation else [])
    data = pd.concat([grid.historical(s) for s in splits], ignore_index=True)
    obs_cols = list(dict.fromkeys(["sample_id", *tilt.TRAIN, *tilt.OBS]))
    raw = pd.concat([pd.read_parquet(s + ".parquet", columns=obs_cols) for s in splits], ignore_index=True)
    raw = raw.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    np.testing.assert_array_equal(raw.sample_id, data.sample_id)
    day = pd.read_parquet(
        dm.CACHE / "daily.parquet",
        columns=["date_enc", "persistence"],
        filters=[("date_enc", "<=", 274 if validation else 249)],
    )
    if "date_enc" in day:
        day = day.set_index("date_enc")
    np.testing.assert_array_equal(data.date_enc.unique(), day.index)
    return data, raw, day


def generate(inputs, key, period):
    k, a, b = period
    data, raw, day = inputs
    pick = data.date_enc <= k - 2
    query = data.date_enc.between(a, b)
    past = data.loc[pick]
    obs = data.loc[query].copy()
    labels = obs.pop("label").to_numpy()
    prefix = "offset_" if key.startswith("offset_") else "baseline_"
    old_file = Path(f"outputs/v10/{prefix}{k}.parquet")
    daily = pd.read_parquet(
        old_file,
        columns=["sample_id", "date_enc", "v6c_trend"],
        filters=[("date_enc", ">=", a), ("date_enc", "<=", b)],
    )
    np.testing.assert_array_equal(daily.sample_id, obs.sample_id)
    base = daily.v6c_trend.to_numpy(float)
    new, old_core = new_scores(
        past, obs, base, k, raw.loc[pick], raw.loc[query], day.loc[: k - 2], day.loc[a:b]
    )
    with np.load(tilt.CACHE / (key + ".npz")) as f:
        dates = f["date"]
        ref = f["V21"]
        np.testing.assert_array_equal(labels, f["label"])
        np.testing.assert_array_equal(obs.date_enc, dates)
        drift = np.max(np.abs(new["replay"] - ref))
        for rebuilt, archived in [(old_core, f["V19"]), (new.pop("replay"), ref)]:
            np.testing.assert_allclose(rebuilt, archived, atol=1e-10, rtol=0)
    return dates, labels, base, dict(V21=ref, **new), float(drift)
