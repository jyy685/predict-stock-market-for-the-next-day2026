"""Post-hoc checks of the V12 strong/weak expert mixture. See Results/V12/stock_followup.md."""

import itertools

import dispersion_v12 as dm
import evaluate_v12 as review
import numpy as np
import pandas as pd
import stock_v12 as stock
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

BASE = stock.BASE
SHUFFLES = 100
DIAGNOSTICS = ("gated", "gated_reverse", "market", "market_reverse")
TRIALS = (
    "equal",
    "gated",
    "gated_reverse",
    "market",
    "market_reverse",
    "market_legacy",
    "prior",
    "prior_reverse",
    "centered",
    "centered_reverse",
)


def weights(pi, q, mean, legacy):
    return dict(
        equal=np.full_like(q, 0.5),
        gated=q,
        gated_reverse=1 - q,
        prior=np.full_like(q, pi),
        prior_reverse=np.full_like(q, 1 - pi),
        centered=np.clip(0.5 + q - pi, 0, 1),
        centered_reverse=np.clip(0.5 + pi - q, 0, 1),
        market=expit(mean),
        market_reverse=expit(-mean),
        market_legacy=expit(legacy),
    )


def mix(base, up, down, w, ids, alpha=0.5):
    mu, r, sd = stock.center(base, ids)
    trade = stock.unit(w[ids] * up + (1.0 - w[ids]) * down, ids)
    z = r / np.maximum(sd[ids], 1e-9)
    result = mu[ids] + sd[ids] * stock.unit((1 - alpha) * z + alpha * trade, ids)
    a, _, b = stock.center(result, ids)
    np.testing.assert_allclose(a, mu, rtol=0, atol=1e-9)
    np.testing.assert_allclose(b, sd, rtol=0, atol=1e-9)
    return result


def predictions(past, obs, dates, base, raw):
    heads, z = dm.forecast(past, obs)
    ids = obs.index.get_indexer(dates)
    pi = float((past.rate > 0.5).mean())
    mu = stock.center(base, ids)[0]
    wt = weights(pi, heads["core"].q.to_numpy(), mu, z.legacy.to_numpy())
    scores = {BASE: base}
    for tag, w in wt.items():
        scores[tag] = mix(base, raw["up"], raw["down"], w, ids)
    return scores, wt


def shuffle_check(block, scores, raw, wt, period):
    """Permute only weights across days. The order inside every stock snapshot stays fixed."""
    y = block.label.to_numpy()
    dates = block.date_enc.to_numpy()
    _, ids, n = np.unique(dates, return_inverse=True, return_counts=True)
    z = stock.unit(scores[BASE], ids)
    boundaries = np.r_[0, n.cumsum()]
    rng = np.random.default_rng(dm.SEED + int(ids.size) + int(dates[0]))
    ix = np.vstack([np.arange(len(n)), np.argsort(rng.random((SHUFFLES, len(n))), axis=1)])
    # Each set starts with its observed, unpermuted order.
    all_w = np.concatenate([wt[name][ix] for name in DIAGNOSTICS], axis=0)
    results = np.empty_like(all_w)
    for i, (a, b) in enumerate(itertools.pairwise(boundaries)):
        w = all_w[:, i : i + 1]
        target = y[a:b]
        p = target.sum()
        vals = w * raw["up"][a:b] + (1 - w) * raw["down"][a:b]
        forecasts = z[a:b] + (vals - vals.mean(1, keepdims=True)) / np.maximum(
            vals.std(1, keepdims=True), 1e-9
        )
        ranks = rankdata(forecasts, axis=1)
        results[:, i] = (ranks @ target - p * (p + 1) / 2) / (p * (len(target) - p))
    return {name: x.mean(1) for name, x in zip(DIAGNOSTICS, np.split(results, len(DIAGNOSTICS)))}


def summarize_shuffles(distributions):
    rows = []
    for key in (*review.PRIMARY, "rolling", "validation"):
        for name in DIAGNOSTICS:
            if key == "rolling":
                x = np.mean([distributions[k][name] for k in review.PRIMARY], axis=0)
            else:
                x = distributions[key][name]
            rows.append(
                dict(
                    period=key,
                    model=name,
                    observed=x[0],
                    permuted_mean=x[1:].mean(),
                    delta=x[0] - x[1:].mean(),
                    q025=np.quantile(x[1:], 0.025),
                    q975=np.quantile(x[1:], 0.975),
                    wins=int((x[0] > x[1:]).sum()),
                    permutations=SHUFFLES,
                )
            )
    return pd.DataFrame(rows)


def run():
    day = dm.table(True)
    data = stock.rows(274)
    folds, info, diagnosis, matrices, byday, perms = [], [], [], {}, {}, {}
    for origin, last in ((100, 249), (150, 199), (200, 249), (250, 274)):
        print("Conditional ranking", origin, flush=True)
        frame, first, raw, _record, _ = stock.generate(day, data, origin, last)
        base = first[BASE]
        train = day.loc[: origin - 2]
        obs = day.loc[origin:last].drop(columns=["positives", "rate"])
        scores, w = predictions(train, obs, frame.date_enc, base, raw)
        for name in ("gated", "gated_reverse", "equal"):
            np.testing.assert_allclose(scores[name], first[name], atol=1e-10, rtol=0)
        np.savez_compressed(
            review.LOCAL / f"experts_{origin}.npz",
            date=frame.date_enc.to_numpy(),
            label=frame.label.to_numpy(),
            base=base,
            up=raw["up"],
            down=raw["down"],
        )
        for key, (k, a, b) in dm.BLOCKS.items():
            if origin != k:
                continue
            select = frame.date_enc.between(a, b).to_numpy()
            block = frame.loc[select].reset_index(drop=True)
            p = {t: v[select] for t, v in scores.items()}
            weights_now = {t: v[a - k : b - k + 1] for t, v in w.items()}
            pair = {t: raw[t][select] for t in ("up", "down")}
            tests, wins, den, daily = review.evaluate_block(block, p, key, extras=TRIALS)
            matrices[key] = wins, den
            byday[key] = daily
            folds.extend(tests)
            info.append(
                pd.DataFrame(weights_now, index=obs.loc[a:b].index).assign(period=key).reset_index()
            )
            if key != "frozen":
                perms[key] = shuffle_check(block, p, pair, weights_now, key)
                for name in DIAGNOSTICS:
                    np.testing.assert_allclose(perms[key][name][0], daily[name].mean(), atol=1e-10, rtol=0)
            y = day.loc[a:b].rate
            diagnostic = pd.DataFrame(daily, index=y.index).assign(period=key, rate=y)
            diagnosis.append(diagnostic.reset_index())
    final, windows = review.summarize(folds, matrices, byday, True)
    final["full_checks"] = final.full_checks & (final.delta_daily > 0)
    null = summarize_shuffles(perms)
    dm.save_csv(pd.DataFrame(folds), "gate_folds.csv")
    dm.save_csv(pd.concat(info), "gate_weights.csv")
    dm.save_csv(pd.concat(diagnosis), "gate_daily.csv")
    dm.save_csv(windows, "gate_windows.csv")
    dm.save_csv(final, "gate_comparison.csv", index=True)
    dm.save_csv(null, "gate_permutation.csv")
    print(
        final[
            [
                "delta_pooled",
                "delta_sparse12",
                "delta4",
                "frozen_delta",
                "delta_daily",
                "val_delta_pooled",
                "val_delta_daily",
                "full_checks",
            ]
        ]
        .round(6)
        .to_string()
    )
    print(null[null.period.isin(["rolling", "validation"])].round(6).to_string(index=False))
    return final


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
