"""V12. Predict next-session breadth, its sign and its distance from 1/2 separately.

Run from the project root. This module only consumes Train and, in --validation mode,
the labeled validation period. A date is one observation for the market models.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path("Results/V12")
CACHE = Path("outputs/market_v5")
RECORD = Path("experiments/dispersion_v12.json")
SEED = 20261215
ORIGINS = (100, 150, 200)
CORE = ("base_chg_iqr", "base_turn_iqr", "base_liq_sd")
X0 = ["breadth", "mean5"]
X1 = X0 + ["abs_today", "mean_abs"]
SIGNALS = {
    "breadth": X0,
    "state": X1,
    "change": X1 + ["z_chg"],
    "turnover": X1 + ["z_turn"],
    "liq_sd": X1 + ["z_liq"],
    "liq_iqr": X1 + ["z_iqr"],
    "shape": X1 + ["tail_asymmetry", "chg_skew"],
    "core": X1 + ["legacy"],
    "free": X1 + ["z_chg", "z_turn", "z_liq"],
    "two": X1 + ["without_liq"],
    "three_iqr": X1 + ["iqr_mix"],
    "float64": X1 + ["high_precision"],
    "rounded": X1 + ["rounded_mix"],
    "tails": X1 + ["legacy", "tail_asymmetry", "chg_skew"],
}
BLOCKS = {
    "100": (100, 100, 149),
    "150": (150, 150, 199),
    "200": (200, 200, 249),
    "frozen": (100, 150, 249),
    "validation": (250, 250, 274),
}


def save_csv(df, name, out=OUT, index=False):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / name, float_format="%.10f", index=index, lineterminator="\n")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def table(validation=False):
    end = 274 if validation else 249
    day = pd.read_parquet(
        CACHE / "daily.parquet",
        filters=[("date_enc", "<=", end)],
        columns=[
            *CORE,
            "liq_iqr",
            "breadth",
            "mean5",
            "persistence",
            "tail_asymmetry",
            "chg_skew",
            "n",
            "rate",
        ],
    )
    np.testing.assert_array_equal(day.index, np.arange(end + 1))
    cols = ["Stk_enc", "date_enc", "feature014", "label", *[f"up_lag{i}" for i in range(5)]]
    splits = ("Train", "Validation") if validation else ("Train",)
    data = (
        pd.concat([pd.read_parquet(name + ".parquet", columns=cols) for name in splits], ignore_index=True)
        .sort_values(["date_enc", "Stk_enc"])
        .reset_index(drop=True)
    )
    daily = data.groupby("date_enc")
    np.testing.assert_array_equal(daily.size(), day.n)
    np.testing.assert_allclose(daily.label.mean(), day.rate, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(daily.feature014.std(), day.base_liq_sd)
    flags = data[cols[4:]]
    levels = flags.where(flags >= 0).groupby(data.date_enc).mean()
    np.testing.assert_allclose(levels.up_lag0, day.breadth)
    np.testing.assert_allclose(levels.mean(axis=1), day.mean5)
    day["abs_today"] = abs(day.breadth - 0.5)
    day["mean_abs"] = abs(levels - 0.5).mean(axis=1)
    day["sd64"] = data.feature014.astype(float).groupby(data.date_enc).std()
    day["sd_round"] = day.base_liq_sd.astype(float).round(4)
    day["sd_expected"] = np.sqrt(day.n / (day.n - 1))
    day["positives"] = daily.label.sum().astype(int)
    return day


def empirical(x, train, midpoint=False):
    """The legacy Gaussian rank uses the right endpoint minus half an observation."""
    ref = np.sort(np.asarray(train, float))
    x = np.asarray(x, float)
    hi = np.searchsorted(ref, x, "right")
    ranks = (hi + np.searchsorted(ref, x, "left")) * 0.5 if midpoint else hi - 0.5
    return ndtri(np.clip(ranks / len(ref), 1e-4, 0.9999))


def design(x, reference):
    if {"rate", "positives", "label"}.intersection(x):
        raise ValueError("Outcomes must not be used as prediction inputs")
    f = x[X1 + ["tail_asymmetry", "chg_skew"]].copy()
    for name, raw in zip(
        ("z_chg", "z_turn", "z_liq", "z_iqr", "z64", "zr"), (*CORE, "liq_iqr", "sd64", "sd_round")
    ):
        f[name] = empirical(x[raw], reference[raw], midpoint=(name == "zr"))
    f["legacy"] = (f.z_chg + f.z_turn + f.z_liq) / 3
    f["without_liq"] = (f.z_chg + f.z_turn) / 2
    f["iqr_mix"] = (f.z_chg + f.z_turn + f.z_iqr) / 3
    f["high_precision"] = (f.z_chg + f.z_turn + f.z64) / 3
    f["rounded_mix"] = (f.z_chg + f.z_turn + f.zr) / 3
    if not np.isfinite(f.to_numpy()).all():
        raise ValueError("Non-finite market input")
    return f


def decompose(q, a, up, down):
    """Independence shortcut versus the conditional law of total expectation."""
    return 0.5 + (2 * q - 1) * a, 0.5 + q * up - (1 - q) * down


def fit_heads(train, future, rate, cols):
    scale = StandardScaler().fit(train[cols])
    x = np.clip(scale.transform(train[cols]), -4.0, 4.0)
    z = np.clip(scale.transform(future[cols]), -4.0, 4.0)
    y = np.asarray(rate)
    pos = y > 0.5
    a = abs(y - 0.5)
    logit = LogisticRegression(C=0.08, max_iter=600, tol=1e-9).fit(x, pos)
    q = logit.predict_proba(z)[:, 1]
    direct = Ridge(alpha=50).fit(x, y).predict(z).clip(0, 1)

    def magnitude(mask):
        return Ridge(alpha=50).fit(x[mask], a[mask]).predict(z).clip(0.0, 0.5)

    amp = magnitude(np.ones(len(x), dtype=bool))
    up, down = magnitude(pos), magnitude(~pos)
    simple, joint = decompose(q, amp, up, down)
    return pd.DataFrame(
        dict(q=q, a=amp, direct=direct, up=up, down=down, product=simple, conditional=joint),
        index=future.index,
    )


def forecast(train, obs):
    if train.index.max() > min(248, obs.index.min() - 2) or not train.index.is_monotonic_increasing:
        raise ValueError("Missing embargo or invalid training prefix")
    if not train.index.is_unique or not obs.index.is_unique:
        raise ValueError("Duplicate date")
    clean = train.drop(columns=["rate", "positives"])
    x, z = design(clean, clean), design(obs, clean)
    heads = {name: fit_heads(x, z, train.rate, cols) for name, cols in SIGNALS.items()}
    y = train.rate.to_numpy()
    p = y > 0.5
    a = abs(y - 0.5)
    heads["constant"] = pd.DataFrame(
        dict(
            q=p.mean(),
            a=a.mean(),
            direct=y.mean(),
            up=a[p].mean(),
            down=a[~p].mean(),
            product=0.5 + (2 * p.mean() - 1) * a.mean(),
            conditional=y.mean(),
        ),
        index=z.index,
    )
    return heads, z


def corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def pooled(y, score):
    """Exact stock-level AUC for predictors that assign one value per day."""
    p = y.positives.to_numpy(float)
    n = y.n.to_numpy() - p
    return roc_auc_score(
        np.r_[np.ones(len(y)), np.zeros(len(y))], np.tile(score, 2), sample_weight=np.r_[p, n]
    )


def day_metrics(y, pred):
    p = y.rate.to_numpy()
    up = p > 0.5
    a = abs(p - 0.5)
    q = pred.q.to_numpy()
    hat = pred.a.to_numpy()
    row = dict(
        brier=np.mean((up - q) ** 2),
        hit=np.mean((q > 0.5) == up),
        sign_auc=roc_auc_score(up, q),
        abs_mae=np.mean(abs(a - hat)),
        abs_rms=np.mean((a - hat) ** 2) ** 0.5,
        abs_rho=corr(a, hat),
    )
    for name in ("direct", "product", "conditional"):
        level = pred[name].to_numpy()
        row.update(
            {
                name + "_auc": pooled(y, level),
                name + "_mae": np.mean(abs(level - p)),
                name + "_rho": corr(level, p),
            }
        )
    return row


def bootstrap_counts(n, seed, reps=3000):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (reps, (n + 4) // 5))
    days = ((starts[:, :, None] + np.arange(5)).reshape(reps, -1)[:, :n]) % n
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.arange(reps)[:, None], days), 1)
    return counts


def audit_precision(day):
    train = day.loc[:249]
    near = abs(train.base_liq_sd.astype(float) - train.sd_expected) < 1e-7
    return dict(
        n=len(train),
        near_formula=int(near.sum()),
        unique32=int(train.base_liq_sd.nunique()),
        unique64=int(train.sd64.nunique()),
        unique_rounded=int(train.sd_round.nunique()),
        rho64=corr(train.base_liq_sd, train.sd64),
        rho_rounded=corr(train.base_liq_sd, train.sd_round),
        rho_n=corr(train.base_liq_sd, train.n),
        rho_n_near=corr(train.base_liq_sd[near], train.n[near]),
        sd_quantiles=train.base_liq_sd.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).to_list(),
    )


def analyze(validation=False):
    day = table(validation)
    output = OUT if validation else Path("outputs/v12/train")
    output.mkdir(parents=True, exist_ok=True)
    rows, forecast_rows, factors, losses, grouped = [], [], [], [], []
    for key, (origin, first, last) in BLOCKS.items():
        if key == "validation" and not validation:
            continue
        train, y = day.loc[: origin - 2], day.loc[first:last]
        heads, z = forecast(train, y.drop(columns=["rate", "positives"]))
        for name, pred in heads.items():
            rows.append(dict(period=key, model=name, **day_metrics(y, pred)))
            if name in ("core", "state"):
                forecast_rows.append(
                    pred.assign(period=key, model=name, rate=y.rate, legacy=z.legacy).reset_index()
                )
        # Direct associations are distinct from conditional model performance.
        for name, values in z.items():
            factors.append(
                dict(
                    period=key,
                    factor=name,
                    signed=corr(values, y.rate),
                    sign_auc=roc_auc_score(y.rate > 0.5, values),
                    absolute=corr(values, abs(y.rate - 0.5)),
                    pooled=pooled(y, values),
                )
            )
        if origin not in ORIGINS or key == "frozen":
            continue
        limits = train.breadth.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
        diff = pd.DataFrame(index=y.index)
        diff["brier"] = ((y.rate > 0.5) - heads["state"].q) ** 2 - ((y.rate > 0.5) - heads["core"].q) ** 2
        diff["abs_mae"] = abs(abs(y.rate - 0.5) - heads["state"].a) - abs(
            abs(y.rate - 0.5) - heads["core"].a
        )
        diff["abs_mse"] = (abs(y.rate - 0.5) - heads["state"].a) ** 2 - (
            abs(y.rate - 0.5) - heads["core"].a
        ) ** 2
        diff["direct_mae"] = abs(y.rate - heads["state"].direct) - abs(y.rate - heads["core"].direct)
        losses.append(
            diff.assign(
                origin=origin,
                bin=1 + np.searchsorted(limits, y.breadth),
                signed=y.rate - 0.5,
                absolute=abs(y.rate - 0.5),
                legacy=z.legacy,
            )
        )
    held = pd.concat(losses)
    checks = {}
    for col in ("brier", "abs_mae", "abs_mse", "direct_mae"):
        points, reps = [], []
        for k in ORIGINS:
            d = held.loc[held.origin == k, col].to_numpy()
            points.append(float(d.mean()))
            reps.append(bootstrap_counts(len(d), SEED + k) @ d / len(d))
        checks[col] = dict(
            mean_reduction=float(np.mean(points)),
            by_fold=points,
            wins=int(np.sum(np.array(points) > 0)),
            interval=np.quantile(np.mean(reps, axis=0), [0.025, 0.975]).tolist(),
        )
    for i, g in held.groupby("bin"):
        grouped.append(
            dict(
                breadth_quintile=i,
                n=len(g),
                brier_gain=g.brier.mean(),
                abs_mae_gain=g.abs_mae.mean(),
                signed_rho=corr(g.legacy, g.signed),
                abs_rho=corr(g.legacy, g.absolute),
            )
        )
    metrics = pd.DataFrame(rows)
    agg = metrics[metrics.period.isin(map(str, ORIGINS))].drop(columns="period").groupby("model").mean()
    save_csv(metrics, "targets_folds.csv", output)
    save_csv(agg, "targets_mean.csv", output, index=True)
    save_csv(pd.DataFrame(factors), "factor_associations.csv", output)
    save_csv(pd.concat(forecast_rows), "market_forecasts.csv", output)
    save_csv(pd.DataFrame(grouped), "breadth_bins.csv", output)
    result = dict(
        protocol_sha256=hashlib.sha256((OUT / "protocol.md").read_bytes()).hexdigest(),
        origins=list(ORIGINS),
        head_inputs=SIGNALS,
        precision=audit_precision(day),
        core_vs_state=checks,
    )
    save_json(output / "target_checks.json", result)
    print("Direction and magnitude, lower Brier and MAE are better")
    print(
        agg[["brier", "sign_auc", "abs_mae", "abs_rho", "direct_auc", "product_auc", "conditional_auc"]]
        .round(5)
        .to_string()
    )
    print("State minus core loss", checks)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true", help="Also report the reused validation block")
    with threadpool_limits(limits=2):
        analyze(parser.parse_args().validation)
