"""Describe the prespecified and diagnostic comparisons. Calculation uses archived scores only."""

import argparse
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v25 as ev
import market_evaluation as metrics
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def audit(v=29):
    out = Path("Results") / f"V{v}"
    store = Path("outputs") / f"v{v}"
    settings = {
        29: (
            ["hurdle", "move", "binary", "standalone"],
            [("hurdle", "binary"), ("hurdle", "move"), ("hurdle", "shuffled")],
        ),
        31: (
            ["new_network", "legacy25", "pooled", "pooled_half", "new_plain"],
            [("new_network", "new_plain"), ("pooled_half", "new_network"), ("pooled_half", "legacy25")],
        ),
    }
    models, contrast = settings[v]
    table = pd.read_csv(out / "days.csv", dtype={"period": str})
    days = pd.concat(
        [
            pd.read_parquet(f"outputs/v14/{p}_features.parquet", columns=["date_enc", "v_ret", "v_missing"])
            for p in ["Train", "Validation"]
        ]
    )
    ret = days[days.v_missing == 0].groupby("date_enc").v_ret
    iqr = ret.quantile(0.75) - ret.quantile(0.25)
    checks = []
    details = []
    paired = []
    for key in ev.PRIMARY + ["validation"]:
        origin, a, b = ev.PERIODS[key]
        with np.load(store / (key + ".npz")) as f:
            y, d, x = [f[col] for col in ["label", "date", "V21"]]
            scores = {
                k: f[k] for k in models + sorted({m for pair in contrast for m in pair} - set(models))
            }
        unique, idx, counts = np.unique(d, return_inverse=True, return_counts=True)
        level = np.bincount(idx, weights=x) / counts
        rate = np.bincount(idx, weights=y) / counts
        threshold = iqr.loc[: origin - 2].quantile(2 / 3)
        high = iqr.loc[a:b].to_numpy() >= threshold
        correct = (level > 0) == (rate > 0.5)
        q = table[table.period == key]
        boundaries = np.r_[0, counts.cumsum()]
        wins = {m: metrics.compare_matrix(y, s, boundaries) for m, s in scores.items()}
        p = np.bincount(idx, weights=y)
        n = np.outer(p, counts - p)
        blocks = dm.bootstrap_counts(len(unique), dm.SEED + int(unique.min()) + len(unique))
        for m, c in contrast:
            diff = wins[m] - wins[c]
            sims = metrics.quadratic(blocks, diff) / metrics.quadratic(blocks, n)
            check = q[q.model == m].change.to_numpy() - q[q.model == c].change.to_numpy()
            raw = np.diag(diff) / np.diag(n)
            np.testing.assert_allclose(raw, check, atol=2e-10)
            paired.append((m, c, key, diff.sum() / n.sum(), raw.mean(), sims))
        for m in models:
            daily = q[q.model == m]
            np.testing.assert_array_equal(daily.date_enc, unique)
            delta = daily.change.to_numpy()
            details.extend(
                dict(
                    model=m,
                    period=key,
                    date_enc=date,
                    level=mu,
                    rate=r,
                    correct=right,
                    iqr=width,
                    high=flag,
                    threshold=threshold,
                    change=move,
                )
                for date, mu, r, right, width, flag, move in zip(
                    unique, level, rate, correct, iqr.loc[a:b], high, delta, strict=True
                )
            )
    df = pd.DataFrame(details)
    for tag, periods in (("rolling", ev.PRIMARY), ("validation", ["validation"])):
        for m, c in contrast:
            vals = [(x, y, s) for t, r, k, x, y, s in paired if (m, c) == (t, r) and k in periods]
            u, z, s = zip(*vals, strict=True)
            lo, hi = np.quantile(np.mean(s, axis=0), [0.025, 0.975])
            checks.append(
                dict(period=tag, model=m, compared_to=c, pooled=np.mean(u), daily=np.mean(z), lo=lo, hi=hi)
            )
    dm.save_csv(pd.DataFrame(checks), "paired_diagnostic.csv", out)
    dm.save_csv(df, "volatility_days.csv", out)
    df["window"] = np.where(df.period == "validation", "validation", "rolling")
    parts = []
    for attr in ("high", "correct"):
        agg = (
            df.groupby(["window", "model", attr])
            .change.agg(n="size", mean="mean", wins=lambda a: (a > 0).sum())
            .reset_index()
        )
        agg = agg.rename(columns={attr: "value"})
        agg["group"] = attr
        parts.append(agg)
    dm.save_csv(pd.concat(parts, ignore_index=True), "volatility.csv", out)
    print(pd.DataFrame(checks).round(7).to_string(index=False))
    print(pd.concat(parts).query("model == @models[0]").round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int, choices=(29, 31), default=29)
    with threadpool_limits(limits=2):
        audit(p.parse_args().version)
