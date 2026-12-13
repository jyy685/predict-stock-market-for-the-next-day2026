"""Time-ordered evaluation with exact per-date AUC contributions."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from snapshot_features import SEED

ORIGINS = (100, 150, 200)
PERIODS = ("100", "150", "200", "frozen", "250")
DRAW_COUNT = 1500


def compare_matrix(truth, scores, boundaries):
    # Cell [i,j] counts correct pairs with a positive in i and a negative in j.
    # Half a point for ties. Sorting the positive vector accelerates searchsorted.
    positives, negatives = [], []
    for a, b in zip(boundaries, boundaries[1:]):
        y = truth[a:b]
        s = scores[a:b]
        positives.append(np.sort(s[y == 1]))
        negatives.append(np.sort(s[y == 0]))
    wins = np.empty((len(positives), len(negatives)))
    for i, pos in enumerate(positives):
        for j, neg in enumerate(negatives):
            if pos[0] > neg[-1]:
                wins[i, j] = len(pos) * len(neg)
            elif pos[-1] < neg[0]:
                wins[i, j] = 0
            else:
                lo = np.searchsorted(neg, pos, side="left").sum()
                hi = np.searchsorted(neg, pos, side="right").sum()
                wins[i, j] = (float(lo) + hi) * .5
    return wins


def block_metrics(y, dates, scores):
    unique, count = np.unique(dates, return_counts=True)
    bounds = np.r_[0, count.cumsum()]
    assert np.array_equal(np.repeat(unique, count), dates) and np.isfinite(scores).all()
    p = np.add.reduceat(y, bounds[:-1]).astype(float)
    q = count - p
    assert min(p.min(), q.min()) > 0
    pairs = np.outer(p, q)
    wins = compare_matrix(y, scores, bounds)
    auc = wins.sum() / pairs.sum()
    np.testing.assert_allclose(auc, roc_auc_score(y, scores), rtol=0, atol=1e-12)
    daily = wins.diagonal() / pairs.diagonal()
    results = {"pooled": auc, "daily": daily.mean(), "worst_day": daily.min(),
               "cross": (wins.sum() - wins.trace()) / (pairs.sum() - pairs.trace())}
    for interval in (6, 9, 12):
        phase = (unique - unique.min()) % interval
        sparse = []
        for offset in range(interval):
            group = np.flatnonzero(phase == offset)
            idx = np.ix_(group, group)
            sparse.append(wins[idx].sum() / pairs[idx].sum())
        results[f"sparse{interval}"] = np.mean(sparse)
    rate = p / count
    level = np.add.reduceat(scores, bounds[:-1]) / count
    gap = rate[:, None] - rate[None, :]
    margin = level[:, None] - level[None, :]
    # Tiny differences from summing centered stock scores do not break day-level ties.
    wrong = np.where(abs(margin) <= 1e-10, .5, (margin * gap) < 0)
    cost = np.triu(np.outer(count, count) * abs(gap) * wrong, 1) / pairs.sum()
    results["large_gap_loss"] = cost[abs(gap) >= .3].sum()
    results["day_regret"] = cost.sum()
    return results, wins, pairs, level, daily


def draws(n):
    # Moving-block bootstrap on chronological dates, with circular end handling.
    rng = np.random.default_rng(SEED + n)
    starts = rng.integers(0, n, (DRAW_COUNT, (n + 4) // 5))
    dates = ((starts[:, :, None] + np.arange(5)) % n).reshape(DRAW_COUNT, -1)[:, :n]
    counts = np.zeros((DRAW_COUNT, n))
    np.add.at(counts, (np.arange(DRAW_COUNT)[:, None], dates), 1)
    return counts


def quadratic(blocks, matrix):
    return np.sum((blocks @ matrix) * blocks, axis=1)


def paired_tests(matrices, denom, seed_offset):
    rng = np.random.default_rng(SEED + seed_offset)
    samples = draws(len(denom))
    # Different draw orders for equally sized folds when computing the rolling mean.
    samples = samples[rng.permutation(DRAW_COUNT)]
    denominator = quadratic(samples, denom)
    loo = 1. - np.eye(len(denom))
    loo_den = quadratic(loo, denom)
    summary, simulated = {}, {}
    for name, wins in matrices.items():
        diff = wins - matrices["base"]
        simulated[name] = quadratic(samples, diff) / denominator
        delta = quadratic(loo, diff) / loo_den
        summary[name] = {"ci95": np.quantile(simulated[name], [.025, .975]).tolist(),
                         "loo_fraction": float((delta > 0).mean()), "loo_min": float(delta.min())}
    return summary, simulated


def evaluate(y, dates, predictions, origin):
    metrics, wins, levels, by_day = {}, {}, {}, {}
    for key, values in predictions.items():
        m, w, pairs, level, daily = block_metrics(y, dates, values)
        metrics[key], wins[key], levels[key], by_day[key] = m, w, level, daily
    tests, deltas = paired_tests(wins, pairs, origin)
    for key, m in metrics.items():
        m.update(tests[key])
        m["rank_corr_base"] = float(spearmanr(levels[key], levels["base"]).statistic)
    return metrics, deltas, levels, by_day


def aggregate(periods, distributions):
    result = {}
    for key, val in periods["250"].items():
        blocks = [periods[str(i)][key] for i in ORIGINS]
        ci = np.quantile(np.mean([distributions[str(i)][key] for i in ORIGINS], axis=0), [.025, .975])
        result[key] = {
            "rolling": np.mean([b["pooled"] for b in blocks]),
            "daily": np.mean([b["daily"] for b in blocks]),
            "sparse": np.mean([b["sparse12"] for b in blocks]),
            "multi_gap": np.mean([b[f"sparse{gap}"] for b in blocks for gap in (6, 9, 12)]),
            "worst_sparse": min(b["sparse12"] for b in blocks),
            "frozen": periods["frozen"][key]["sparse12"],
            "large_gap_loss": np.mean([b["large_gap_loss"] for b in blocks]),
            "val_pooled": val["pooled"], "val_daily": val["daily"], "val_large_loss": val["large_gap_loss"],
            "win_folds": sum(int(b["pooled"] > periods[str(i)]["base"]["pooled"])
                             for b, i in zip(blocks, ORIGINS)),
            "roll_low": ci[0], "roll_high": ci[1],
            "val_low": val["ci95"][0], "val_high": val["ci95"][1],
        }
    return result


def select(summary):
    """Freeze selection criteria before looking at any test predictions."""
    b = summary["base"]
    controls = {"base", "old_beta", "day_only", "placebo", "row_shuffled", "correct_shuffled",
                "v6_cold", "v3", "v4"}
    candidates = [k for k in summary if k not in controls]

    def utility(k):
        s = summary[k]
        return np.mean([s["rolling"], s["multi_gap"], s["worst_sparse"], s["frozen"]])

    def passes(k):
        s = summary[k]
        return (s["win_folds"] >= 2 and s["rolling"] >= b["rolling"] and s["sparse"] >= b["sparse"]
                and s["worst_sparse"] >= b["worst_sparse"] - .003
                and s["frozen"] >= b["frozen"] - .001 and s["val_pooled"] >= b["val_pooled"] - .002
                and s["val_daily"] >= b["val_daily"] - .002 and utility(k) > utility("base"))

    eligible = [k for k in candidates if passes(k)]
    selected = max(eligible, key=utility) if eligible else "base"
    v5 = [k for k in candidates if not k.startswith("v6_") and k != "transition"]
    v6 = [k for k in candidates if k.startswith("v6_") or k == "transition"]
    return {"selected": selected, "eligible": eligible, "v5_research": max(v5, key=utility),
            "v6_research": max(v6, key=utility), "utility": {k: utility(k) for k in summary}}


def calibrate(scores, y):
    # Constrain the slope to be positive, preserving AUC while adjusting probabilities.
    def objective(params):
        z = params[0] + params[1] * scores
        residual = expit(z) - y
        return np.mean(np.logaddexp(0, z) - y * z), np.array([residual.mean(), (residual * scores).mean()])

    result = minimize(objective, [0., 1.], method="L-BFGS-B", jac=True, bounds=[(None, None), (.01, 10.)])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
