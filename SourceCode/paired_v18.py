"""V18 historical paired test of price conditioning and heterogeneous responses."""

from pathlib import Path

import dispersion_v12 as dm
import market_evaluation as ev
import market_export as export
import model_v14 as price
import numpy as np
import pandas as pd
import review_v16 as vr
import sensitivity_v16 as sens
import stock_v12 as stock
from threadpoolctl import threadpool_limits

OUT = Path("Results/V18")
CACHE = Path("outputs/v18")
RECORD = Path("experiments/paired_v18.json")
PRIMARY = ["100", "150", "200"]
OFFSETS = {f"offset_{k}": (k, k, k + 49) for k in (75, 125, 175, 225)}
BASE = "V12"
CHOICE = "paired"
NAMES = [BASE, "price", "response", CHOICE]
SEED = 20261215


def blend(base, new, ids, w=0.5):
    if not (0 <= w <= 1):
        raise ValueError("Invalid convex combination")
    mu, r, sd = stock.center(base, ids)
    if min(sd) < 1e-8 or not np.isfinite(new).all():
        raise ValueError("Invalid scores")
    z = stock.unit((1 - w) * r / sd[ids] + w * stock.unit(new, ids), ids)
    out = mu[ids] + sd[ids] * z
    for x, y in zip(stock.center(base, ids)[::2], stock.center(out, ids)[::2]):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    return out


def combine(p12, p14, flow, obs, model):
    idx = obs.idx
    mu, _r, sd = stock.center(p12, idx)
    for base in [p14, flow]:
        m, _, s = stock.center(base, idx)
        np.testing.assert_allclose(m, mu, atol=1e-9, rtol=0)
        np.testing.assert_allclose(s, sd, atol=1e-9, rtol=0)
    c = model.components(obs)
    v = sens.responses(c, idx, mu)
    result = {
        BASE: p12,
        "price": p14,
        "response": blend(p12, v["full"], idx),
        CHOICE: blend(p14, v["full"], idx),
        "w25": blend(p14, v["full"], idx, 0.25),
        "with_graph": blend(flow, v["full"], idx),
        "no_id": blend(p14, v["common"], idx),
        "shuffle_id": blend(p14, v["shuffle_id"], idx),
        "reverse_direction": blend(p14, v["reverse"], idx),
    }
    return result


def historical(key, origin, a, b, panel, target):
    obs = panel.cut(a, b)
    y = target[obs.keys.index]
    with np.load(price.CACHE / (key + ".npz")) as source:
        np.testing.assert_array_equal(source["label"], y)
        np.testing.assert_array_equal(source["dates"], obs.keys.date_enc)
        s, p, f = [source[n] for n in (BASE, "nongraph", "flow")]
    expected = vr.reference(obs, y, origin, key.startswith("offset_"))
    np.testing.assert_allclose(expected, s, atol=1e-10, rtol=0)
    fitted = vr.get_fit(panel, target, origin)
    scores = combine(s, p, f, obs, fitted)
    existing = vr.CACHE / f"scores_{key}.npz"
    if existing.is_file() and key in dm.BLOCKS:
        with np.load(existing) as cached:
            np.testing.assert_array_equal(cached["date"], obs.keys.date_enc)
            np.testing.assert_array_equal(cached["stock"], obs.stk)
            np.testing.assert_allclose(cached["mix_half"], scores["response"], atol=1e-9, rtol=0)
    return scores, obs.keys.date_enc.to_numpy(), y


def paired(key, scores, dates, y):
    d, idx, n = np.unique(dates, return_inverse=True, return_counts=True)
    base = scores[BASE]
    m = stock.center(base, idx)[0]
    rate = np.bincount(idx, weights=y) / n
    rows = {
        "period": key,
        "date_enc": d,
        "n": n,
        "rate": rate,
        "market": m,
        "aligned": (rate > 0.5) == (m > 0),
    }
    x = scores["price"] - base
    z = scores["response"] - base
    rows["corr"] = np.bincount(idx, weights=stock.unit(x, idx) * stock.unit(z, idx)) / n
    for k in NAMES:
        _, mat, den, _, day = ev.block_metrics(y, dates, scores[k])
        rows[k] = day
        if k == BASE:
            original = mat
        diff = mat - original
        rows[k + "_share"] = 0.5 * (diff.sum(axis=0) + diff.sum(axis=1)) / den.sum()
    return pd.DataFrame(rows)


def confidence(scores, dates, y, seed):
    weights = dm.bootstrap_counts(len(np.unique(dates)), seed)
    levels = {}
    day_scores = {}
    for name in NAMES:
        _, mat, den, _, auc = ev.block_metrics(y, dates, scores[name])
        levels[name] = ev.quadratic(weights, mat) / ev.quadratic(weights, den)
        day_scores[name] = weights @ auc / len(auc)
    return {k: (levels[CHOICE] - levels[k], day_scores[CHOICE] - day_scores[k]) for k in NAMES[:-1]}


def comparisons(folds):
    out = []
    for section, span in (
        ("rolling", PRIMARY),
        ("offset", list(OFFSETS)),
        ("frozen", ["frozen"]),
        ("validation", ["validation"]),
    ):
        rows = folds[folds.period.isin(span)]
        chosen = rows[rows.model == CHOICE].set_index("period")
        for name in [BASE, "price", "response", "no_id", "shuffle_id", "with_graph", "reverse_direction"]:
            baseline = rows[rows.model == name].set_index("period")
            diff = (
                chosen[["pooled", "sparse12", "daily", "four"]]
                - baseline[["pooled", "sparse12", "daily", "four"]]
            )
            out.append(
                dict(
                    period=section,
                    versus=name,
                    wins=int((diff.pooled > 0).sum()),
                    sparse_wins=int((diff.sparse12 > 0).sum()),
                    n=len(diff),
                    **diff.mean().to_dict(),
                )
            )
    return pd.DataFrame(out)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    panel, y = sens.read_panels(True)
    days, folds, boot = [], [], []
    for key, (origin, first, last) in {**dm.BLOCKS, **OFFSETS}.items():
        scores, dates, truth = historical(key, origin, first, last, panel, y)
        np.savez_compressed(CACHE / (key + ".npz"), date=dates, label=truth, **scores)
        folds.extend(price.evaluate(scores, dates, truth, key))
        days.append(paired(key, scores, dates, truth))
        if key in PRIMARY:
            boot.append(confidence(scores, dates, truth, SEED + origin))
        print(key, "computed", flush=True)
    folds = pd.DataFrame(folds)
    daily = pd.concat(days, ignore_index=True)
    groups = []
    t = daily[daily.period.isin(PRIMARY)].copy()
    for name, mask in {
        "all": np.ones(len(t), bool),
        "both": (t.price > t.V12) & (t.response > t.V12),
        "price_only": (t.price > t.V12) & (t.response <= t.V12),
        "response_only": (t.price <= t.V12) & (t.response > t.V12),
        "neither": (t.price <= t.V12) & (t.response <= t.V12),
        "aligned": t.aligned,
        "opposed": ~t.aligned,
        "strong_day": abs(t.rate - 0.5) > 0.25,
        "close_day": abs(t.rate - 0.5) <= 0.25,
    }.items():
        r = t[mask]
        groups.append(
            dict(
                group=name,
                count=len(r),
                wins=(r.paired > r.V12).sum(),
                corr=r["corr"].mean(),
                worst=(r.paired - r.V12).min(),
                contribution=r.paired_share.sum() / 3,
                **{k: float((r[k] - r.V12).mean()) for k in NAMES[1:]},
            )
        )
    intervals = []
    for k in NAMES[:-1]:
        for i, metric in enumerate(["pooled", "daily"]):
            change = np.mean([b[k][i] for b in boot], axis=0)
            lo, med, hi = np.quantile(change, [0.025, 0.5, 0.975])
            intervals.append(
                dict(versus=k, metric=metric, lo=lo, median=med, hi=hi, positive=(change > 0).mean())
            )
    intervals = pd.DataFrame(intervals)
    summary = price.combine(folds)
    pair = comparisons(folds)
    for name, table, index in (
        ("summary", summary, True),
        ("daily", daily, False),
        ("folds", folds, False),
        ("comparison", pair, False),
        ("groups", pd.DataFrame(groups), False),
        ("uncertainty", intervals, False),
    ):
        dm.save_csv(table, name + ".csv", OUT, index=index)
    dm.save_json(
        RECORD,
        dict(
            protocol=export.sha256(OUT / "protocol.md"),
            reference=BASE,
            primary=CHOICE,
            train_max=248,
            uses_test=False,
            seed=SEED,
            summary=summary.to_dict("index"),
        ),
    )
    print(summary.round(6).to_string())
    print(pair[pair.versus.isin(NAMES)].round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
