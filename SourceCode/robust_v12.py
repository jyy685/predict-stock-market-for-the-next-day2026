"""Stress tests for the selected follow-up. Never uses the competition test panel."""

import argparse
import itertools

import dispersion_v12 as dm
import evaluate_v12 as ev12
import gates_v12 as gates
import numpy as np
import offset_windows as ow
import pandas as pd
import public_v12 as public
import stock_v12 as stock
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

BASE = stock.BASE
CAPACITY = {
    "small": dict(stock.SETTINGS, max_depth=3, num_leaves=6, n_estimators=40),
    "primary": stock.SETTINGS,
    "large": dict(stock.SETTINGS, max_depth=5, num_leaves=20, n_estimators=96),
}


def market_mix(base, up, down, ids):
    mu = stock.center(base, ids)[0]
    return gates.mix(base, up, down, expit(mu), ids)


def offset_base(block, k):
    f = pd.read_parquet(f"outputs/v10/offset_{k}.parquet")
    for key in stock.KEYS:
        np.testing.assert_array_equal(f[key].to_numpy(), block[key].to_numpy())
    return f.v6c_trend.to_numpy()


def check_weight_timing(y, base, u, v, ids):
    """All nonzero circular shifts. Diagnostic only. Preserves order of adjacent weights."""
    mu = stock.center(base, ids)[0]
    z0 = stock.unit(base, ids)
    w = expit(mu)
    boundaries = np.r_[0, np.bincount(ids).cumsum()]
    curves = []
    for i, (a, b) in enumerate(itertools.pairwise(boundaries)):
        a1 = w[(i - np.arange(len(w))) % len(w)][:, None]
        blend = a1 * u[a:b] + (1 - a1) * v[a:b]
        s = z0[a:b] + (blend - blend.mean(1, keepdims=True)) / np.maximum(blend.std(1, keepdims=True), 1e-9)
        p = y[a:b].sum()
        curves.append((rankdata(s, axis=1) @ y[a:b] - 0.5 * p * (p + 1)) / (p * (b - a - p)))
    means = np.mean(curves, axis=0)
    return dict(
        true_auc=means[0],
        shifted_mean=means[1:].mean(),
        better_shifts=int(np.sum(means[1:] > means[0])),
        shifts=len(means) - 1,
    )


def rerun():
    data = stock.rows(274)
    summary, timing = [], []
    dates = (*dm.ORIGINS, 250, *ow.ALTERNATE)
    for k in dates:
        last = min(274, k + 49)
        block = data[data.date_enc.between(k, last)].reset_index(drop=True)
        train = data[data.date_enc <= k - 2]
        future = block.drop(columns="label")
        ids = block.date_enc.to_numpy() - k
        base = offset_base(block, k) if k in ow.ALTERNATE else stock.reference(block, k)[0]
        choices = {"primary": CAPACITY["primary"]} if k in ow.ALTERNATE else CAPACITY
        scores = {BASE: base}
        for name, cfg in choices.items():
            print("Robustness", k, name, flush=True)
            raw = stock.fit_stock_models(train, future, k, settings=cfg, include_global=False)
            u, v = (stock.unit(raw[key], ids) for key in ("up", "down"))
            scores[name] = market_mix(base, u, v, ids)
            if name == "primary":
                timing.append(
                    dict(period=k, **check_weight_timing(block.label.to_numpy(), base, u, v, ids))
                )
        scoreset, _, _, _ = ev12.evaluate_block(block, scores, k, extras=choices)
        ref = scoreset[0]
        for item in scoreset[1:]:
            report = dict(
                origin=k,
                setting=item["model"],
                panel="offset" if k in ow.ALTERNATE else ("rolling" if k < 250 else "validation"),
            )
            for key in ("pooled", "sparse12", "daily", "cross"):
                report["delta_" + key] = item[key] - ref[key]
            if item["model"] == "primary":
                np.testing.assert_allclose(item["daily"], timing[-1]["true_auc"], rtol=0, atol=1e-10)
            summary.append(report)
    results = pd.DataFrame(summary)
    shifts = pd.DataFrame(timing)
    ref = pd.read_csv(dm.OUT / "gate_folds.csv")
    for k in (*dm.ORIGINS, 250):
        key = str(k) if k != 250 else "validation"
        block = ref[ref.period == key].set_index("model")
        cols = ["daily", "pooled", "sparse12"]
        gain = block.loc["market", cols] - block.loc[BASE, cols]
        got = results[(results.origin == k) & (results.setting == "primary")].iloc[0]
        np.testing.assert_allclose(
            gain.to_numpy(float), got[["delta_" + x for x in cols]].to_numpy(float), rtol=0, atol=2e-9
        )
    print(results.round(6).to_string(index=False))
    print(shifts.round(5).to_string(index=False))
    dm.save_csv(results, "gate_robustness.csv")
    dm.save_csv(shifts, "time_placebo.csv")
    return results


def stress():
    """Same early fit, sampled dates and held-out row partitions as public_v12."""
    panel = stock.rows(274)
    block = panel[panel.date_enc >= 50].reset_index(drop=True)
    with np.load(ev12.LOCAL / "early.npz") as f:
        np.testing.assert_array_equal(block.date_enc, f["date"])
        np.testing.assert_array_equal(block.label, f["label"])
        base = f[BASE]
        values = market_mix(base, f["expert_up"], f["expert_down"], f["date"] - 50)
        predictions = {BASE: base, "market": values}
    days, a, b = public.schedules(5000)
    byday = public.parts_by_day(block, predictions, days, a, b)
    byrow = public.parts_by_row(block, predictions, days[: public.N_ROWS], byday)
    report = []
    for name, d in (
        ("by_day", byday),
        ("by_day_matched", {k: x[: public.N_ROWS] for k, x in byday.items()}),
        ("by_row", byrow),
    ):
        report.extend(public.summarize(d, name))
    result = pd.DataFrame(report)
    ref = pd.read_csv(dm.OUT / "split_sensitivity.csv")
    for col in ("mean_auc", "mean_abs_gap"):
        np.testing.assert_allclose(
            ref[ref.model == BASE][col], result[result.model == BASE][col], atol=1e-9, rtol=0
        )
    delta = byday["market"][:, 0] - byday[BASE][:, 0]
    print("18 days", delta.mean(), np.mean(delta > 0), np.mean(delta >= 0.00660), flush=True)
    result["share_gain_00660"] = [
        (np.mean((dist[tag][:, 0] - dist[BASE][:, 0]) >= 0.00660))
        for dist in (byday, byrow, byrow)
        for tag in predictions
    ]
    dm.save_csv(result, "gate_splits.csv")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "offset", "sparse"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage in ("all", "offset"):
            rerun()
        if args.stage in ("all", "sparse"):
            stress()
