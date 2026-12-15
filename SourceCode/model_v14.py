"""V14. Historical experiments. Never open Test or use validation responses for fitting."""

import argparse
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v12 as review
import features_v14 as ft
import lightgbm as lgb
import market_export as export
import numpy as np
import pandas as pd
import price_v14 as price
import robust_v12 as robust
import stock_v12 as stock
import width_v13 as width
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CACHE = price.CACHE
OUT = price.OUT
RECORD = Path("experiments/price_v14.json")
BANDS = {
    "shape": stock.INPUTS + ft.SHAPE,
    "order": stock.INPUTS + ft.SHAPE + ft.ORDER,
    "level": stock.INPUTS + ft.SHAPE + ft.ORDER + ft.LEVEL,
    "flow": stock.INPUTS + ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW,
    "nongraph": ft.FRESH + ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW,
}


def panels():
    node = stock.rows(274).reset_index(drop=True)
    daily = pd.concat([pd.read_parquet(CACHE / (s + "_market.parquet")) for s in ("Train", "Validation")])
    raw = pd.concat(
        [pd.read_parquet(CACHE / (s + "_features.parquet")) for s in ("Train", "Validation")],
        ignore_index=True,
    )
    for key in ("sample_id", "date_enc"):
        np.testing.assert_array_equal(node[key], raw[key])
    np.testing.assert_array_equal(daily.index, np.arange(275))
    data = pd.concat([node, raw.drop(columns=ft.KEYS)], axis=1)
    return data, daily


def guard(past, obs, origin):
    if (
        "label" in obs
        or "rate" in obs
        or past.date_enc.max() > min(249, origin - 2)
        or obs.date_enc.min() < origin
        or origin > 275
        or obs.date_enc.max() > (292 if origin == 275 else 274)
        or not past.date_enc.is_monotonic_increasing
        or not obs.date_enc.is_monotonic_increasing
    ):
        raise ValueError("Invalid prediction window")
    if origin == 275:
        np.testing.assert_array_equal(past.date_enc.unique(), np.arange(250))
        np.testing.assert_array_equal(obs.date_enc.unique(), np.arange(275, 293))


def experts(past, obs, origin, cols, settings=None):
    guard(past, obs, origin)
    if {"label", "date_enc", "sample_id", "Stk_enc"}.intersection(cols):
        raise ValueError("No target or identifier may enter features")
    bull = past.groupby("date_enc").label.transform("mean").to_numpy() > 0.5
    scores = []
    for mask in (bull, ~bull):
        training = past.loc[mask, ["date_enc", "label"] + cols]
        model = lgb.LGBMClassifier(**(stock.SETTINGS if settings is None else settings))
        model.fit(training[cols], training.label, sample_weight=stock.weights(training))
        scores.append(model.predict_proba(obs[cols], raw_score=True))
    return scores


def joint(past, obs, origin, daily, extended):
    """One ungrouped linear probability model for individual rows, day weights sum to 1."""
    guard(past, obs, origin)
    if "label" in daily or "rate" in daily:
        raise ValueError("No outcome on the market table")
    market = ft.STATE + (ft.ALL_DAY if extended else [])
    cols = ft.FRESH + (ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW if extended else [])

    def design(block):
        return np.column_stack(
            (block[cols].to_numpy(np.float32), daily.loc[block.date_enc, market].to_numpy(np.float32))
        )

    n = past.groupby("date_enc").label.transform("size").to_numpy()
    x = design(past)
    scaler = StandardScaler().fit(x, sample_weight=1 / n)
    x = scaler.transform(x).clip(-4.0, 4.0)
    model = Ridge(alpha=50.0, solver="cholesky").fit(
        x, past.label.to_numpy(np.float32), sample_weight=1 / n
    )
    return model.predict(scaler.transform(design(obs)).clip(-4.0, 4.0)).astype(float)


def adjust(past, obs, origin, daily, reference):
    guard(past, obs, origin)
    if "label" in daily or "rate" in daily:
        raise ValueError("No outcome on the market table")
    y = past.groupby("date_enc").label.mean()
    dates = obs.date_enc.unique()
    ids = np.searchsorted(dates, obs.date_enc.to_numpy())

    def project(cols):
        s = StandardScaler().fit(daily.loc[y.index, cols])
        m = Ridge(alpha=100.0).fit(s.transform(daily.loc[y.index, cols]).clip(-4, 4), y)
        return m.predict(s.transform(daily.loc[dates, cols]).clip(-4, 4))

    before = project(ft.STATE)
    changes = {}
    for group, columns in {**ft.DAY_GROUPS, "all": ft.ALL_DAY}.items():
        after = project(ft.STATE + columns)
        changes["m_" + group] = reference + 2 * (after - before)[ids]
    return changes


def get_reference(panel, day, key, origin, first, last):
    block = panel.loc[panel.date_enc.between(first, last)]
    if key.startswith("offset_"):
        _, s, dates, y = width.alternate(origin, day, panel)
        b = robust.offset_base(block, origin)
    else:
        _x, s, dates, y = width.historical(origin, first, last, day)
        b = stock.reference(block, origin)[0]
    np.testing.assert_array_equal(dates, block.date_enc)
    np.testing.assert_array_equal(y, block.label)
    return b, s, dates, y


def mixed(base, scores, ids):
    v = robust.market_mix(base, stock.unit(scores[0], ids), stock.unit(scores[1], ids), ids)
    for z, u in zip(stock.center(v, ids)[::2], stock.center(base, ids)[::2]):
        np.testing.assert_allclose(z, u, atol=1e-9, rtol=0)
    return v


def predict(panel, daily, day, key, origin, first, last, chosen=None):
    past = panel.loc[panel.date_enc <= origin - 2]
    obs = panel.loc[panel.date_enc.between(first, last)].drop(columns="label")
    b, s, dates, y = get_reference(panel, day, key, origin, first, last)
    ids = dates - first
    scores = {"V12": s}
    if chosen is None:
        for extended in (False, True):
            scores["raw_price" if extended else "raw_control"] = joint(past, obs, origin, daily, extended)
        scores.update(adjust(past, obs, origin, daily, s))
    for name, cols in BANDS.items():
        if chosen is not None and name not in chosen:
            continue
        preds = experts(past, obs, origin, cols)
        scores[name] = mixed(b, preds, ids)
        print(key, name, "scored", flush=True)
    return scores, dates, y


def evaluate(scores, dates, y, key):
    if next(iter(scores)) != "V12":
        raise ValueError("Missing V12 comparison")
    out = []
    for name, s in scores.items():
        metrics, a, b, _, _days = width.ev.block_metrics(y, dates, s)
        if name == "V12":
            old = metrics
            wins = a
        diff = a - wins
        drop = 1 - np.eye(len(a))
        loo = width.ev.quadratic(drop, diff) / width.ev.quadratic(drop, b)
        row = dict(
            period=key,
            model=name,
            auc=metrics["pooled"],
            fixed12=metrics["sparse12"],
            daily_auc=metrics["daily"],
            min_loo=loo.min(),
            max_loo=loo.max(),
        )
        for k in ("pooled", "daily", "sparse12", "sparse9", "sparse6", "cross"):
            row[k] = metrics[k] - old[k]
        if len(a) == 50:
            masks = review.sparse_four()
            delta = width.ev.quadratic(masks, diff) / width.ev.quadratic(masks, b)
            row.update(four=delta.mean(), share4=(delta > 1e-12).mean())
        out.append(row)
    return out


def combine(folds):
    rows = []
    for name, group in folds.groupby("model"):
        main = group[group.period.isin(review.PRIMARY)]
        if len(main) != 3:
            raise ValueError("Incomplete primary folds")
        t = main[["pooled", "daily", "sparse12", "four", "share4"]].mean().to_dict()
        frozen = group.loc[group.period == "frozen"].iloc[0]
        val = group.loc[group.period == "validation"].iloc[0]
        t.update(
            model=name,
            wins=(main.pooled > 0).sum(),
            sparse_wins=(main.sparse12 > 0).sum(),
            frozen=frozen.sparse12,
            val=val.pooled,
            val_daily=val.daily,
            val_sparse=val.sparse12,
            worst_loo=main.min_loo.min(),
        )
        t["checks"] = bool(
            min(t[x] for x in ("pooled", "sparse12", "four", "frozen", "val")) > 0
            and min(t["wins"], t["sparse_wins"]) >= 2
            and (name.startswith("m_") or t["daily"] > 0)
        )
        rows.append(t)
    return pd.DataFrame(rows).set_index("model")


def main(offset=False):
    panel, daily = panels()
    day = dm.table(True)
    np.testing.assert_allclose(daily.today, day.breadth)
    old = pd.read_csv(dm.OUT / "gate_folds.csv")
    folds = []
    windows = {f"offset_{k}": (k, k, k + 49) for k in (75, 125, 175, 225)} if offset else dm.BLOCKS
    prefix = "offset_" if offset else ""
    for key, (origin, a, b) in windows.items():
        scores, dates, y = predict(panel, daily, day, key, origin, a, b)
        np.savez_compressed(CACHE / (key + ".npz"), dates=dates, label=y, **scores)
        sub = evaluate(scores, dates, y, key)
        if not offset:
            ref = old[(old.model == "market") & (old.period == key)].iloc[0]
            np.testing.assert_allclose(
                [sub[0]["auc"], sub[0]["daily_auc"], sub[0]["fixed12"]],
                [ref.pooled, ref.daily, ref.sparse12],
                atol=1e-9,
                rtol=0,
            )
        folds.extend(sub)
        print(key, "complete", flush=True)
    results = pd.DataFrame(folds)
    dm.save_csv(results, prefix + "folds.csv", OUT)
    if not offset:
        summary = combine(results)
        dm.save_csv(summary, "summary.csv", OUT, index=True)
        dm.save_json(
            RECORD,
            dict(
                protocol=export.sha256(OUT / "protocol.md"),
                reference="V12",
                train_max=248,
                uses_test=False,
                summary=summary.to_dict("index"),
            ),
        )
    else:
        summary = results.groupby("model")[["pooled", "daily", "sparse12", "four", "share4"]].mean()
        dm.save_csv(summary, "offset_summary.csv", OUT, index=True)
    print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().offset)
