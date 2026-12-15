"""V12 stock tests. No score is selected from submissions or from test-set features."""

from pathlib import Path

import dispersion_v12 as dm
import lightgbm as lgb
import numpy as np
import pandas as pd
import snapshot_features as sf

BASE = "V8-B"
# Inputs are observable within the current snapshot, never an inferred calendar or label.
INPUTS = [*sf.NODE, "s1", "s2", "s3", "s4", "n0", "n1", "n2", "n3", "n4", *sf.NETWORK, *sf.OVERLAP]
KEYS = ["sample_id", "date_enc", "label"]
STOCK = ("global", "equal", "gated", "gated_reverse")
TRIALS = (
    "global",
    "gated",
    "low_width",
    "high_width",
    "q_width",
    "symmetric",
    "conditional",
    "conditioned_stocks",
)
STRESS = (BASE, "global", "gated", "low_width", "conditional", "conditioned_stocks")
SETTINGS = dict(
    objective="binary",
    learning_rate=0.055,
    n_estimators=64,
    max_depth=4,
    num_leaves=12,
    min_child_samples=300,
    reg_lambda=10.0,
    verbosity=-1,
    random_state=dm.SEED,
    n_jobs=4,
    deterministic=True,
    force_col_wise=True,
)


def rows(last):
    if last > 274:
        raise ValueError("Historical panels only")
    data = pd.read_parquet(
        dm.CACHE / "rows.parquet", columns=KEYS + INPUTS, filters=[("date_enc", "<=", last)]
    )
    if (
        data.sample_id.duplicated().any()
        or not data.date_enc.is_monotonic_increasing
        or not data.label.isin([0.0, 1.0]).all()
        or not np.isfinite(data[INPUTS]).all().all()
    ):
        raise ValueError("Historical cache is not a valid ordered panel")
    return data


def reference(block, origin):
    """Use the pre-calibration score and insist on exact ID, day and target alignment."""
    a, b = int(block.date_enc.min()), int(block.date_enc.max())
    if a < origin or b > 274:
        raise ValueError("Out-of-period baseline")
    path = Path(f"outputs/v10/baseline_{origin}.parquet")
    source = pd.read_parquet(
        path,
        columns=KEYS + ["v6c_trend", "industry_joint"],
        filters=[("date_enc", ">=", a), ("date_enc", "<=", b)],
    )
    for key in KEYS:
        np.testing.assert_array_equal(block[key].to_numpy(), source[key].to_numpy())
    return source.v6c_trend.to_numpy(float), source.industry_joint.to_numpy(float)


def weights(frame):
    # Total weight is equal per date, split evenly over the two label classes.
    if frame.groupby("date_enc").label.nunique().min() != 2:
        raise ValueError("At least one training day lacks a class")
    count = frame.groupby(["date_enc", "label"]).label.transform("size").to_numpy()
    w = 1.0 / count
    return w / w.mean()


def fit_stock_models(past, obs, origin, settings=None, include_global=True):
    final = origin == 275
    if (
        "label" in obs
        or past.date_enc.max() > min(249, origin - 2)
        or obs.date_enc.min() < origin
        or obs.date_enc.max() > (292 if final else 274)
    ):
        raise ValueError("Invalid stock fit/predict boundary")
    if final:
        np.testing.assert_array_equal(past.date_enc.unique(), np.arange(250))
        np.testing.assert_array_equal(obs.date_enc.unique(), np.arange(275, 293))
    labels = past.groupby("date_enc").label.mean()
    bull = past.date_enc.map(labels).to_numpy() > 0.5
    result = {}
    for name, mask in (("global", np.ones(len(past), bool)), ("up", bull), ("down", ~bull)):
        if name == "global" and not include_global:
            continue
        group = past[mask]
        model = lgb.LGBMClassifier(**(SETTINGS if settings is None else settings))
        model.fit(group[INPUTS], group.label, sample_weight=weights(group))
        result[name] = model.predict_proba(obs[INPUTS], raw_score=True)
    return result


def center(x, ids):
    count = np.bincount(ids)
    if np.any(count == 0):
        raise ValueError("Only ordered, contiguous historical panels are expected")
    mean = np.bincount(ids, weights=x) / count
    r = x - mean[ids]
    sd = np.sqrt(np.bincount(ids, weights=r**2) / count)
    return mean, r, sd


def unit(x, ids):
    _, r, sd = center(x, ids)
    return r / np.maximum(sd[ids], 1e-9)


def score(past, obs, dates, base, raw):
    """All future arguments are label-free. True market direction is never an input."""
    if "label" in obs or "rate" in obs or "positives" in obs:
        raise ValueError("Outcomes forbidden")
    ids = obs.index.get_indexer(dates)
    if (ids < 0).any() or np.any(np.diff(ids) < 0):
        raise ValueError("Missing daily context")
    heads, _ = dm.forecast(past, obs)
    state, core = heads["state"], heads["core"]
    q, a = core.q.to_numpy(), core.a.to_numpy()
    center_a = float(abs(past.rate - 0.5).mean())
    mu, r, sigma = center(base, ids)
    m = mu[ids]
    strength = np.tanh((a - center_a) / 0.05)
    scales = {
        "narrow": np.full(len(a), 0.5),
        "wide": np.full(len(a), 1.5),
        "old_width": 1.5 - np.tanh(abs(obs.persistence.to_numpy()) / 0.05),
        "low_width": 1 - 0.5 * strength,
        "high_width": 1 + 0.5 * strength,
        "q_width": 1 - np.abs(q - 0.5),
        "state_width": 1 - 0.5 * np.tanh((state.a.to_numpy() - center_a) / 0.05),
    }
    pred = {BASE: base}
    for name, w in scales.items():
        assert (w > 0).all()
        pred[name] = m + w[ids] * r
    # Small, bounded, one-variable shifts, holding the stock order fixed. Direction alone
    # uses half the local logistic slope around p=.5 and the Train mean amplitude.
    levels = {
        "direction": 0.5 + (2 * core.q - 1) * center_a,
        "direct": core.direct,
        "symmetric": core["product"],
        "conditional": core.conditional,
        "state_direct": state.direct,
    }
    for name, values in levels.items():
        shift = 2 * (values.to_numpy() - past.rate.mean())
        pred[name] = base + shift[ids]

    z = {k: unit(v, ids) for k, v in raw.items()}
    z["equal"] = unit(0.5 * z["up"] + 0.5 * z["down"], ids)
    z["gated"] = unit(q[ids] * z["up"] + (1 - q[ids]) * z["down"], ids)
    z["gated_reverse"] = unit((1 - q[ids]) * z["up"] + q[ids] * z["down"], ids)
    z0 = unit(base, ids)
    for key in STOCK:
        # Replace half the stock score without changing the day's mean or dispersion.
        blended = unit(0.5 * z0 + 0.5 * z[key], ids)
        pred[key] = m + sigma[ids] * blended
    pred["conditioned_stocks"] = pred["conditional"] + (pred["gated"] - base)
    for key in (*STOCK, "conditioned_stocks"):
        mk, _, sk = center(pred[key], ids)
        np.testing.assert_allclose(sk, sigma, atol=1e-9, rtol=0)
        if key != "conditioned_stocks":
            np.testing.assert_allclose(mk, mu, atol=1e-9, rtol=0)
    # Feature-only record for later inspection. No outcome or oracle signal.
    info = pd.DataFrame(
        dict(mu=mu, sigma=sigma, q=q, a=a, estimated_p=core.conditional, width=scales["low_width"]),
        index=obs.index,
    )
    return pred, z, info


def generate(day, data, origin, last):
    past = data[data.date_enc <= origin - 2]
    block = data[data.date_enc.between(origin, last)].reset_index(drop=True)
    train = day.loc[: origin - 2]
    obs = day.loc[origin:last].drop(columns=["rate", "positives"])
    np.testing.assert_array_equal(train.n, past.groupby("date_enc").size())
    np.testing.assert_allclose(train.rate, past.groupby("date_enc").label.mean())
    raw = fit_stock_models(past, block.drop(columns="label"), origin)
    base, v9 = reference(block, origin)
    predictions, expert, info = score(train, obs, block.date_enc, base, raw)
    return block, predictions, expert, info, v9
