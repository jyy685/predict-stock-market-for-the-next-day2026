"""V12 paired evaluation. Execute from the project root after the V10 baseline cache."""

import argparse
from itertools import combinations
from pathlib import Path

import dispersion_v12 as dm
import market_evaluation as ev
import numpy as np
import pandas as pd
import stock_v12 as stock
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

BASE = stock.BASE
PRIMARY = list(map(str, dm.ORIGINS))
LOCAL = Path("outputs/v12")
OUTPUT = dm.OUT


def sparse_four():
    dates = np.array(list(combinations(range(17), 4))) + 11 * np.arange(4)
    assert dates.max() == 49 and np.diff(dates, axis=1).min() == 12 and len(dates) == 2380
    masks = np.zeros((len(dates), 50))
    masks[np.arange(len(dates))[:, None], dates] = 1.0
    return masks


def minority_stat(y, scores):
    # On strong days look for non-risers at the bottom; on weak days risers at the top.
    # Use fractional weights for the boundary tie. Exact 50/50 dates have no minority.
    rate = np.mean(y)
    ranks = rankdata(scores)
    n = len(y)
    positives = y.sum()
    auc = (np.dot(ranks, y) - positives * (positives + 1) * 0.5) / (positives * (n - positives))
    if rate == 0.5:
        return auc, np.nan
    target, priority = (1 - y, -scores) if rate > 0.5 else (y, scores)
    k = int(np.ceil(0.1 * n))
    t = np.partition(priority, n - k)[n - k]
    above = priority > t
    tied = priority == t
    precision = (target[above].sum() + (k - above.sum()) * target[tied].mean()) / k
    return auc, precision - target.mean()


def expert_audit(block, pred, experts, info, period):
    # Using realised labels is only permitted in this reporting function.
    records = []
    sources = {name: pred[name] for name in [BASE, *stock.STOCK]}
    sources.update({"raw_" + name: val for name, val in experts.items()})
    for d, positions in block.groupby("date_enc", sort=True).indices.items():
        y = block.label.to_numpy()[positions]
        rate = y.mean()
        values = {name: v[positions] for name, v in sources.items()}
        which = "raw_up" if rate > 0.5 else "raw_down"
        forecast = "raw_up" if info.loc[d, "q"] > 0.5 else "raw_down"
        values["conditional_hard"] = values[forecast]
        values["oracle_direction_audit_only"] = values[which]
        for name, v in values.items():
            auc, lift = minority_stat(y, v)
            records.append(
                dict(
                    period=period,
                    date_enc=d,
                    model=name,
                    daily=auc,
                    minority_lift=lift,
                    up_day=int(rate > 0.5),
                    extreme=int(abs(rate - 0.5) >= 0.2),
                    rate=rate,
                )
            )
    return records


def evaluate_block(block, preds, key, extras=()):
    dates = block.date_enc.to_numpy()
    y = block.label.to_numpy()
    matrices, rows, diag = {}, [], {}
    for name, score in preds.items():
        metrics, wins, denom, _level, daily = ev.block_metrics(y, dates, score)
        if name == BASE:
            reference = daily
        if name not in (*stock.STOCK, "conditioned_stocks", *extras):
            np.testing.assert_allclose(reference, daily, rtol=0, atol=1e-12)
        matrices[name] = wins
        diag[name] = daily
        rows.append(dict(period=key, model=name, **metrics))
    return rows, matrices, denom, diag


def summarize(folds, mats, daily, validation):
    frame = pd.DataFrame(folds)
    avg = frame[frame.period.isin(PRIMARY)].drop(columns="period").groupby("model").mean()
    order = frame[frame.period == "100"].model.tolist()
    ref = avg.loc[BASE]
    a = avg[["pooled", "sparse12", "daily", "cross"]].loc[order].copy()
    for col in ("pooled", "sparse12", "daily", "cross"):
        a["delta_" + col] = a[col] - ref[col]
    masks = sparse_four()
    checks, inter = [], []
    for tag in order:
        points = []
        ci_pool, ci_daily, ci_4, all_loo = [], [], [], []
        for k in dm.ORIGINS:
            key = str(k)
            wins, den = mats[key]
            diff = wins[tag] - wins[BASE]
            freq = dm.bootstrap_counts(50, dm.SEED + k)
            ci_pool.append(ev.quadratic(freq, diff) / ev.quadratic(freq, den))
            ci_daily.append(freq @ (daily[key][tag] - daily[key][BASE]) / 50)
            loo = 1.0 - np.eye(50)
            shift = ev.quadratic(loo, diff) / ev.quadratic(loo, den)
            all_loo.append(shift)
            g = ev.quadratic(masks, diff) / ev.quadratic(masks, den)
            # All 2,380 windows share dates. Only use them as a stress test.
            ci_4.append(g.mean())
            points.append(
                dict(
                    model=tag,
                    period=key,
                    delta4=g.mean(),
                    positive4=(g > 0).mean(),
                    loo_min=shift.min(),
                    loo_max=shift.max(),
                )
            )
        inter.extend(points)
        cols = frame[frame.model == tag].set_index("period")
        base = frame[frame.model == BASE].set_index("period")
        roll = (
            cols.loc[PRIMARY, ["pooled", "sparse12", "daily"]]
            - base.loc[PRIMARY, ["pooled", "sparse12", "daily"]]
        )
        pooled = np.quantile(np.mean(ci_pool, axis=0), [0.025, 0.975])
        within = np.quantile(np.mean(ci_daily, axis=0), [0.025, 0.975])
        freeze = float(cols.loc["frozen", "sparse12"] - base.loc["frozen", "sparse12"])
        # Removing one historical day affects only one of the three fold means.
        loo = np.array([all_loo[j] / 3 + (roll.pooled.sum() - roll.pooled.iloc[j]) / 3 for j in range(3)])
        review = dict(
            model=tag,
            delta4=np.mean(ci_4),
            frozen_delta=freeze,
            wins=(roll.pooled > 1e-12).sum(),
            sparse_wins=(roll.sparse12 > 1e-12).sum(),
            lo=pooled[0],
            hi=pooled[1],
            daily_lo=within[0],
            daily_hi=within[1],
            loo_lo=loo.min(),
            loo_hi=loo.max(),
        )
        rolling = (
            roll.pooled.mean() > 0
            and roll.sparse12.mean() > 0
            and review["delta4"] > 0
            and freeze > 0
            and review["wins"] >= 2
            and review["sparse_wins"] >= 2
        )
        if tag in (*stock.STOCK, "conditioned_stocks"):
            rolling = rolling and roll.daily.mean() > 0
        review["rolling_checks"] = bool(rolling)
        if validation:
            for col in ("pooled", "daily"):
                review["val_" + col] = cols.loc["validation", col]
                review["val_delta_" + col] = cols.loc["validation", col] - base.loc["validation", col]
            review["full_checks"] = bool(rolling and review["val_delta_pooled"] >= 0)
        checks.append(review)
    merged = a.join(pd.DataFrame(checks).set_index("model"))
    return merged, pd.DataFrame(inter)


def panel_metrics(controls):
    # Equal date weighting in each slice. The three primary folds all have 50 dates.
    train = controls[controls.period.isin(PRIMARY)]
    out = []
    for tag, x in (("train", train), ("validation", controls[controls.period == "validation"])):
        if x.empty:
            continue
        for subgroup, part in (
            ("all", x),
            ("strong", x[x.up_day == 1]),
            ("weak", x[x.up_day == 0]),
            ("extreme", x[x.extreme == 1]),
            ("ordinary", x[x.extreme == 0]),
        ):
            tab = (
                part.groupby("model")
                .agg(
                    dates=("date_enc", "size"),
                    daily=("daily", "mean"),
                    minority_lift=("minority_lift", "mean"),
                )
                .reset_index()
            )
            out.append(tab.assign(period=tag, regime=subgroup))
    return pd.concat(out, ignore_index=True)


def check_baseline(summary, validation):
    history = pd.read_csv("Results/V11/replication.csv", index_col="model")
    for label, old in ((BASE, BASE), ("old_width", "adaptive_width")):
        match = {"pooled": "rolling", "sparse12": "sparse"}
        if validation:
            match["val_pooled"] = "val_pooled"
        for a, b in match.items():
            np.testing.assert_allclose(summary.loc[label, a], history.loc[old, b], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        history.loc[BASE, "frozen"] + summary.loc["old_width", "frozen_delta"],
        history.loc["adaptive_width", "frozen"],
        rtol=0,
        atol=2e-8,
    )


def run(validation=False):
    output = OUTPUT if validation else LOCAL / "train"
    day = dm.table(validation)
    data = stock.rows(int(day.index.max()))
    folds, expert, details, matrices, daily = [], [], [], {}, {}
    for origin in (*dm.ORIGINS, *([250] if validation else [])):
        print("Model origin", origin, flush=True)
        end = {100: 249, 150: 199, 200: 249, 250: 274}[origin]
        rows, scores, raw, info, _ = stock.generate(day, data, origin, end)
        # One historical score per sample. These arrays never contain oracle predictions.
        LOCAL.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            LOCAL / f"predictions_{origin}.npz",
            date=rows.date_enc.to_numpy(),
            label=rows.label.to_numpy(),
            **scores,
        )
        for key, (start, a, b) in dm.BLOCKS.items():
            if origin != start:
                continue
            select = rows.date_enc.between(a, b).to_numpy()
            block = rows.loc[select].reset_index(drop=True)
            pred = {k: v[select] for k, v in scores.items()}
            isolated = {k: v[select] for k, v in raw.items()}
            tests, wins, pairs, byday = evaluate_block(block, pred, key)
            matrices[key] = wins, pairs
            daily[key] = byday
            folds.extend(tests)
            context = info.loc[a:b]
            details.append(context.assign(period=key).reset_index())
            expert.extend(expert_audit(block, pred, isolated, context, key))
            print("Scored", key, "rows", len(block), flush=True)
    summary, stability = summarize(folds, matrices, daily, validation)
    check_baseline(summary, validation)
    controls = pd.DataFrame(expert)
    panel = panel_metrics(controls)
    dm.save_csv(summary, "paired.csv", output, index=True)
    dm.save_csv(pd.DataFrame(folds), "stock_folds.csv", output)
    dm.save_csv(stability, "windows.csv", output)
    dm.save_csv(pd.concat(details), "components.csv", output)
    dm.save_csv(panel, "stock_diagnostics.csv", output)
    dm.save_csv(controls, "stock_days.csv", LOCAL)
    print(
        summary[
            [
                "delta_pooled",
                "delta_sparse12",
                "delta4",
                "delta_daily",
                "frozen_delta",
                "lo",
                "hi",
                *(["val_delta_pooled", "full_checks"] if validation else ["rolling_checks"]),
            ]
        ]
        .round(6)
        .to_string()
    )
    print(panel.query("period=='train' and regime=='all'").round(6).to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args().validation)
