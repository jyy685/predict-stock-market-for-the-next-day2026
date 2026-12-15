"""Historical sensitivity to an unknown public/private split. No test-set input."""

import argparse

import dispersion_v12 as dm
import evaluate_v12 as ev12
import joint_v8 as v8
import market_evaluation as ev
import market_v10 as v10
import numpy as np
import pandas as pd
import stock_v12 as stock
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

BASE = stock.BASE
NAMES = (*stock.STRESS, "V9", "size_safe", "equal", "gated_reverse")
N_ROWS = 512


def historical():
    day = dm.table(validation=True)
    data = stock.rows(274)
    frame, scores, raw, info, v9 = stock.generate(day, data, 50, 274)
    # Reuse exact historical V10 and V9 controls, fitted only through session 48.
    context, _ = v10.features()
    available = context.loc[50:274].drop(columns=v10.v6.OUTCOMES)
    delta = v10.adjustments(context.loc[:48], available)
    scores["V9"] = v9
    scores["size_safe"] = scores[BASE] + frame.date_enc.map(delta.size_safe).to_numpy()
    return frame, scores, raw, info


def schedules(draws):
    rng = np.random.default_rng(dm.SEED + 2)
    dates = v8.schedules(size=draws) - 50
    order = np.argsort(rng.random(dates.shape), axis=1)
    public = np.take_along_axis(dates, order[:, :5], axis=1)
    private = np.take_along_axis(dates, order[:, 5:], axis=1)
    return dates, public, private


def parts_by_day(frame, scores, days, public, private):
    n = np.bincount(frame.date_enc.to_numpy() - 50)
    y = frame.label.to_numpy()
    edges = np.r_[0, n.cumsum()]
    pos = np.add.reduceat(y, edges[:-1])
    denom = np.outer(pos, n - pos)
    masks = []
    for indices in (days, public, private):
        mask = np.zeros((len(indices), len(n)))
        mask[np.arange(len(mask))[:, None], indices] = 1.0
        masks.append(mask)
    np.testing.assert_array_equal(masks[0], masks[1] + masks[2])
    out = {}
    # Quantities are AUC on each of the selected sets of historical dates, not a
    # weighted average of scores already computed under a different split.
    for key, sc in scores.items():
        wins = ev.compare_matrix(y, sc, edges)
        np.testing.assert_allclose(wins.sum() / denom.sum(), roc_auc_score(y, sc), atol=1e-12, rtol=0)
        out[key] = np.stack([ev.quadratic(m, wins) / ev.quadratic(m, denom) for m in masks], axis=1)
        for j, mask in enumerate(masks):
            chosen = mask[0, frame.date_enc.to_numpy() - 50] > 0
            np.testing.assert_allclose(
                out[key][0, j], roc_auc_score(y[chosen], sc[chosen]), atol=1e-12, rtol=0
            )
    return out


def split_auc(y, score, public):
    """Unweighted exact AUC for the complement and selected rows, respecting ties."""
    order = np.argsort(score, kind="stable")
    truth = y[order].astype(np.int64)
    selected = public[order]
    sorted_scores = score[order]
    tied = np.any(sorted_scores[1:] == sorted_scores[:-1])
    if tied:
        left = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    result = []
    for keep in (selected, ~selected):
        p = truth * keep
        q = keep - p
        if tied:
            p = np.add.reduceat(p, left)
            q = np.add.reduceat(q, left)
        result.append(p @ (np.cumsum(q) - 0.5 * q) / (p.sum() * q.sum()))
    return result


def parts_by_row(frame, scores, days, full):
    rng = np.random.default_rng(dm.SEED + 1)
    n = np.bincount(frame.date_enc.to_numpy() - 50)
    edges = np.r_[0, n.cumsum()]
    y = frame.label.to_numpy()
    output = {k: np.zeros((len(days), 3)) for k in scores}
    for i, ds in enumerate(days):
        ix = np.concatenate([np.arange(edges[d], edges[d + 1]) for d in ds])
        chosen = np.zeros(len(ix), dtype=bool)
        chosen[rng.choice(len(ix), size=round(0.3 * len(ix)), replace=False)] = True
        for k, v in scores.items():
            output[k][i, 0] = full[k][i, 0]
            target, score = y[ix], v[ix]
            output[k][i, 1:] = split_auc(target, score, chosen)
            if i == 0:
                for j, w in enumerate((chosen, ~chosen)):
                    np.testing.assert_allclose(
                        output[k][i, 1 + j], roc_auc_score(target[w], score[w]), rtol=0, atol=1e-12
                    )
        if (i + 1) % 128 == 0:
            print("Row splits", i + 1, flush=True)
    return output


def summarize(parts, kind):
    rows = []
    for name, auc in parts.items():
        delta = auc - parts[BASE]
        available = (abs(delta[:, 1]) > 1e-12) & (abs(delta[:, 2]) > 1e-12)
        opposite = np.sign(delta[:, 1]) != np.sign(delta[:, 2])
        keep = delta[:, 1] > 1e-12
        rows.append(
            dict(
                split=kind,
                model=name,
                draws=len(auc),
                mean_auc=auc[:, 0].mean(),
                gain=delta[:, 0].mean(),
                public_gain=delta[:, 1].mean(),
                private_gain=delta[:, 2].mean(),
                public_wins=keep.mean(),
                private_wins=(delta[:, 2] > 1e-12).mean(),
                mean_abs_gap=abs(auc[:, 1] - auc[:, 2]).mean(),
                mean_abs_gain_gap=abs(delta[:, 1] - delta[:, 2]).mean(),
                non_tied=int(available.sum()),
                opposite_share=opposite[available].mean() if available.any() else np.nan,
                private_win_given_public_win=(delta[keep, 2] > 1e-12).mean() if keep.any() else np.nan,
                full_q05=np.quantile(delta[:, 0], 0.05),
                full_q95=np.quantile(delta[:, 0], 0.95),
            )
        )
    return rows


def public_selection(parts, kind, menu):
    names = list(menu)
    values = np.stack([parts[k] for k in names], axis=1)
    idx = np.arange(len(values))
    favorite = values[:, :, 1].argmax(axis=1)
    picked = values[idx, favorite] - parts[BASE]
    # A two-slot stress test uses the two highest public scores. A fixed V8-B plus
    # one alternative is also scored. Neither reflects an observed private result.
    best_two = np.argsort(-values[:, :, 1], axis=1, kind="stable")[:, :2]
    private_two = values[idx[:, None], best_two, 2].max(axis=1) - parts[BASE][:, 2]
    return dict(
        split=kind,
        menu=",".join(names),
        draws=len(idx),
        best_public_mean_gain=picked[:, 1].mean(),
        same_choice_private_gain=picked[:, 2].mean(),
        top_two_private_best_gain=private_two.mean(),
        private_below_base=(picked[:, 2] < -1e-12).mean(),
        both_private_below_base=(private_two < -1e-12).mean(),
    )


def run(draws=5000, rows=N_ROWS):
    if not 1 <= rows <= draws:
        raise ValueError("Invalid comparison counts")
    frame, preds, raw, info = historical()
    scores = {k: preds[k] for k in NAMES}
    cache = ev12.LOCAL
    cache.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        cache / "early.npz",
        date=frame.date_enc.to_numpy(),
        label=frame.label.to_numpy(),
        **scores,
        **{"expert_" + k: v for k, v in raw.items()},
    )
    dm.save_csv(info, "early_market.csv", cache, index=True)
    dates, public, private = schedules(draws)
    print("Whole-day schedules", draws, flush=True)
    whole = parts_by_day(frame, scores, dates, public, private)
    if draws == 5000:
        old = pd.read_csv("Results/V10/stress.csv", index_col=0)
        for tag, ref in ((BASE, "v6c_trend"), ("V9", "industry_joint"), ("size_safe", "size_safe")):
            np.testing.assert_allclose(whole[tag][:, 0].mean(), old.loc[ref, "mean"], rtol=0, atol=1e-8)
    random = parts_by_row(frame, scores, dates[:rows], whole)
    results, selection = [], []
    for key, dist in (
        ("by_day", whole),
        ("by_day_matched", {k: v[:rows] for k, v in whole.items()}),
        ("by_row", random),
    ):
        results.extend(summarize(dist, key))
        for group in ((BASE, "V9", "size_safe"), NAMES):
            selection.append(public_selection(dist, key, group))
    table = pd.DataFrame(results)
    print(
        table[table.split != "by_day_matched"][
            ["split", "model", "gain", "mean_abs_gap", "opposite_share", "private_win_given_public_win"]
        ]
        .round(5)
        .to_string(index=False)
    )
    dest = dm.OUT if (draws, rows) == (5000, N_ROWS) else cache / "smoke"
    dm.save_csv(table, "split_sensitivity.csv", dest)
    dm.save_csv(pd.DataFrame(selection), "split_selection.csv", dest)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(20, 5) if args.smoke else run()
