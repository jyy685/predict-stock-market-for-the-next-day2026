"""Historical counterfactual checks for the proposed V21 submission."""

import dispersion_v12 as dm
import factors_v15 as graph
import market_evaluation as ev
import numpy as np
import pandas as pd
import public_v12 as public
import stress_v14 as stress
import tilt_v21 as tilt
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

COUNT = 100


def group_null(past, obs, fit, day, base, y, origin):
    history = past.assign(rank=past.groupby("date_enc").feature012.rank(pct=True))
    groups = history.groupby("Stk_enc")["rank"].mean()
    groups = pd.qcut(groups.reindex(fit[1]), 5, labels=False).to_numpy()
    rng = np.random.default_rng(dm.SEED + origin)
    perm = np.tile(np.arange(len(groups)), (COUNT + 1, 1))
    for r in perm[1:]:
        for j in range(5):
            sub = groups == j
            r[sub] = rng.permutation(r[sub])
    weights = graph.regime(fit[3], day)
    flags = obs[tilt.OBS[2:]].to_numpy(float)
    signed = np.where(flags >= 0, 2 * flags - 1, 0.0)
    daily = []
    for w, ix in zip(weights, obs.groupby("date_enc", sort=True).indices.values(), strict=True):
        pos = fit[1].get_indexer(obs.Stk_enc.to_numpy()[ix])
        loadings = fit[2][perm[:, pos]]
        loadings[:, pos < 0, :] = 0.0
        signal = signed[ix]
        good = signal != 0
        x = (signal - signal.sum(0) / np.maximum(good.sum(0), 1)) * good
        signal = loadings @ (loadings.transpose(0, 2, 1) @ x) - (loadings**2).sum(2, keepdims=True) * x
        slope = (signal[:, :, 1:] * x[:, :4]).sum((1, 2)) / (
            (signal[:, :, 1:] ** 2).sum((1, 2)) + 0.04 * x[:, 1:].size
        )
        vec = signal[:, :, 0]
        ctx = (
            np.tanh(slope[:, None] / 0.2)
            * (vec - vec.mean(1, keepdims=True))
            / np.maximum(vec.std(1, keepdims=True), 0.05)
        )
        old = base[ix]
        pred = (old - old.mean()) / old.std() + 0.2 * w * ctx
        labels = y[ix]
        pos = labels.sum()
        auc = (rankdata(pred, axis=1) @ labels - pos * (pos + 1) / 2) / (pos * (len(ix) - pos))
        daily.append(auc)
    return np.vstack(daily)


def run():
    raw = pd.concat(
        [pd.read_parquet(f"{s}.parquet", columns=tilt.FIELDS) for s in ("Train", "Validation")],
        ignore_index=True,
    ).sort_values(["date_enc", "Stk_enc"])
    day = dm.table(True)[["persistence"]]
    boot = {"V12": [], "V19": []}
    checks = []
    effects = []
    means = []
    for name, (k, a, b) in dm.BLOCKS.items():
        past = raw[raw.date_enc <= k - 2]
        future = raw[raw.date_enc.between(a, b)]
        fit = tilt.build_fit(past, day.loc[: k - 2])
        with np.load(tilt.CACHE / (name + ".npz")) as data:
            y, d, old, base, new = [data[key] for key in ("label", "date", "V12", "V19", "V21")]
        np.testing.assert_array_equal(d, future.date_enc)
        curves = group_null(past, future, fit, day.loc[a:b], base, y, k)
        _, wins, pairs, m, auc = ev.block_metrics(y, d, new)
        np.testing.assert_allclose(curves[:, 0], auc, atol=1e-11, rtol=0)
        idx = d - a
        rate = np.bincount(idx, weights=y) / np.bincount(idx)
        values = dict(
            period=name,
            date_enc=np.arange(a, b + 1),
            auc=auc,
            market=m,
            rate=rate,
            null_mean=curves[:, 1:].mean(1),
        )
        counts = dm.bootstrap_counts(len(rate), dm.SEED + k)
        for label, s in [("V12", old), ("V19", base)]:
            _, other, _, _, prior = ev.block_metrics(y, d, s)
            values[label] = prior
            diff = wins - other
            change = ev.quadratic(counts, diff) / ev.quadratic(counts, pairs)
            daily = counts @ (auc - prior) / len(rate)
            if name in ("100", "150", "200"):
                boot[label].append(np.column_stack([change, daily]))
        effects.append(pd.DataFrame(values))
        means.append((name, curves.mean(0)))
        print(name, "permutations checked", flush=True)
    means.append(("rolling", np.mean([v for tag, v in means if tag in ["100", "150", "200"]], axis=0)))
    for name, series in means:
        null = series[1:]
        checks.append(
            dict(
                period=name,
                auc=series[0],
                null_mean=null.mean(),
                beats=int((series[0] > null).sum()),
                null_hi=np.quantile(null, 0.95),
                observed_minus_null=series[0] - null.mean(),
            )
        )
    results = pd.DataFrame(checks)
    bounds = []
    for label, data in boot.items():
        for metric, delta in zip(["pooled", "daily"], np.mean(data, axis=0).T, strict=True):
            lo, mid, hi = np.quantile(delta, [0.025, 0.5, 0.975])
            bounds.append(
                dict(reference=label, metric=metric, lo=lo, median=mid, hi=hi, positive=(delta > 0).mean())
            )
    dm.save_csv(results, "permutation.csv", tilt.OUT)
    dm.save_csv(pd.concat(effects, ignore_index=True), "attribution.csv", tilt.OUT)
    dm.save_csv(pd.DataFrame(bounds), "uncertainty.csv", tilt.OUT)
    print(results.round(6).to_string(index=False))
    print(pd.DataFrame(bounds).round(6).to_string(index=False))


def simulation():
    rows = []
    with np.load(tilt.CACHE / "early.npz") as f:
        scores = {key: f[key] for key in ("V12", "V19", "V21")}
        block = pd.DataFrame(dict(date_enc=f["date"], label=f["label"]))
    rng = np.random.default_rng(dm.SEED + 321)
    for name, m, n in [("train16", 200, 16), ("historical18", 225, 18)]:
        mask = block.date_enc.to_numpy() < 50 + m
        s = {k: x[mask] for k, x in scores.items()}
        dates, part, rest = stress.sample_dates(rng, m, n, 5000, 5)
        full = public.parts_by_day(block[mask], s, dates, part, rest)
        row = public.parts_by_row(block[mask], s, dates[:512], full)
        for tag, parts in (("by_day", full), ("by_row", row)):
            for ref in ["V12", "V19"]:
                diff = parts["V21"] - parts[ref]
                for j, split in enumerate(("all", "public", "private")):
                    delta = diff[:, j]
                    lo, mid, hi = np.quantile(delta, [0.05, 0.5, 0.95])
                    rows.append(
                        dict(
                            scope=name,
                            unit=tag,
                            reference=ref,
                            split=split,
                            reps=len(delta),
                            mean=delta.mean(),
                            median=mid,
                            low=lo,
                            high=hi,
                            win=(delta > 0).mean(),
                            disagree=(diff[:, 1] * diff[:, 2] < 0).mean(),
                        )
                    )
    dm.save_csv(pd.DataFrame(rows), "split_risk.csv", tilt.OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
        simulation()
