"""Time-safe stock score scaling. Only historical V12 predictions enter these checks."""

from pathlib import Path

import dispersion_v12 as dm
import evaluate_v12 as review
import market_evaluation as ev
import market_export as export
import numpy as np
import pandas as pd
import robust_v12 as robustness
import stock_v12 as stock
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path("Results/V13")
CACHE = Path("outputs/v13")
RECORD = Path("experiments/width_v13.json")
COLUMNS = ["market", "strength", "agreement", "blend_scale", "breadth_alignment"]
BASE = "V12"
ANCHOR = "fitted50"


def daily_input(dates, base, u, v, breadth):
    """All features are computed on one available snapshot. No future outcomes enter."""
    days, ids, n = np.unique(dates, return_inverse=True, return_counts=True)
    if np.any(ids[1:] < ids[:-1]) or len(days) != len(breadth):
        raise ValueError("Date order or coverage mismatch")
    mu = stock.center(base, ids)[0]
    w = expit(mu)[ids]
    s = robustness.market_mix(base, u, v, ids)
    m, _r, sd = stock.center(s, ids)
    if np.any(sd < 1e-9):
        raise ValueError("No stock dispersion to calibrate")
    x = pd.DataFrame(
        dict(
            market=m,
            strength=abs(m),
            sigma=sd,
            agreement=np.bincount(ids, weights=u * v) / n,
            blend_scale=stock.center(w * u + (1.0 - w) * v, ids)[2],
            breadth_alignment=m * (np.asarray(breadth) - 0.5),
        ),
        index=days,
    )
    x.index.name = "date_enc"
    return x, s


def historical(origin, first, last, day):
    """Read expert scores produced strictly before first. Early fit is not a calibration label."""
    if first < origin or last > 274:
        raise ValueError("Invalid history")
    path = review.LOCAL / ("early.npz" if origin == 50 else f"experts_{origin}.npz")
    with np.load(path) as f:
        mask = (f["date"] >= first) & (f["date"] <= last)
        dates, y = f["date"][mask], f["label"][mask]
        b, u, v = [
            f[k][mask]
            for k in ((stock.BASE, "expert_up", "expert_down") if origin == 50 else ("base", "up", "down"))
        ]
    x, s = daily_input(dates, b, u, v, day.loc[first:last, "breadth"])
    ids = dates - first
    np.testing.assert_array_equal(x.index, np.arange(first, last + 1))
    np.testing.assert_array_equal(day.loc[first:last, "positives"], np.bincount(ids, weights=y))
    np.testing.assert_array_equal(day.loc[first:last, "n"], np.bincount(ids))
    return x, s, dates, y


def calibration_table(day):
    pieces = []
    for k in (50, 100, 150, 200):
        x, s, dates, y = historical(k, k, k + 49, day)
        ids = dates - k
        n = np.bincount(ids)
        # Daily z scores have zero mean, so E[z*y] = Cov(z,y).
        z = stock.unit(s, ids)
        cov = np.bincount(ids, weights=y * z) / n
        rate = np.bincount(ids, weights=y) / n
        pieces.append(x.assign(rate=rate, stock_slope=cov, train_end=k - 2))
    result = pd.concat(pieces)
    if (result.index < result.train_end + 2).any() or not result.index.is_unique:
        raise ValueError("OOF time order")
    return result


def fit_scale(history, obs, prior=50):
    if {"label", "rate", "stock_slope", "train_end"}.intersection(obs):
        raise ValueError("Outcomes forbidden")
    if len(history) < 20:
        raise ValueError("Fewer than 20 prior OOF dates")
    if (
        history.index.max() > min(obs.index.min() - 2, 249)
        or (history.index < history.train_end + 2).any()
        or not history.index.is_unique
    ):
        raise ValueError("Invalid calibration window")
    avg = history.market.mean()
    var = np.mean((history.market - avg) ** 2)
    cov = np.mean((history.market - avg) * (history.rate - history.rate.mean()))
    b_raw = cov / max(var, 1e-8)
    c_raw = history.stock_slope.mean()
    f = len(history) / (len(history) + prior)
    b = max(0.025, f * b_raw + (1 - f) * 0.1)
    c = f * c_raw + (1 - f) * 0.005
    scale = StandardScaler().fit(history[COLUMNS])
    model = Ridge(alpha=100).fit(scale.transform(history[COLUMNS]), history.stock_slope - c_raw)
    deviation = model.predict(np.clip(scale.transform(obs[COLUMNS]), -3.0, 3.0))
    dynamic = c + np.clip(f * deviation, -0.5 * abs(c), 0.5 * abs(c))
    denominator = b * obs.sigma.to_numpy()
    w = np.clip(c / denominator, 0.5, 4.0)
    d = np.clip(dynamic / denominator, 0.5, 4.0)
    info = dict(
        days=len(history),
        last=int(history.index.max()),
        market_slope=b_raw,
        stock_slope=c_raw,
        adjusted_b=b,
        adjusted_c=c,
        prior=prior,
        mean_weight=w.mean(),
        dynamic_mean=d.mean(),
    )
    return w, d, info


def variants(history, x, base, dates):
    idx = x.index.get_indexer(dates)
    if (idx < 0).any():
        raise ValueError("Unmatched date")
    m = x.market.to_numpy()[idx]
    w = {
        "half": np.full(len(x), 0.5),
        "double": np.full(len(x), 2.0),
        "four": np.full(len(x), 4.0),
        "soft_market": 1.5 - np.tanh(abs(x.market.to_numpy())),
        "disagreement": 0.75 + 0.25 * x.agreement.to_numpy(),
    }
    fit = []
    for k in (25, 50, 100):
        simple, dynamic, meta = fit_scale(history, x, k)
        w["fitted" + str(k)] = simple
        if k == 50:
            w["adaptive"] = dynamic
        fit.append(meta)
    scores = {BASE: base}
    for name, weight in w.items():
        assert np.min(weight) > 0
        scores[name] = m + weight[idx] * (base - m)
        np.testing.assert_allclose(stock.center(scores[name], idx)[0], x.market, atol=1e-9, rtol=0)
    return scores, fit


def period(scores, dates, y, name):
    rows = []
    masks = review.sparse_four() if len(np.unique(dates)) == 50 else None
    for key, s in scores.items():
        metrics, wins, den, _, day = ev.block_metrics(y, dates, s)
        if key == BASE:
            ref = metrics
            matrix = wins
            old = day
        np.testing.assert_array_equal(day, old)
        change = {
            col: metrics[col] - ref[col] for col in ("pooled", "cross", "sparse12", "sparse9", "sparse6")
        }
        diff = wins - matrix
        if masks is not None:
            gain = ev.quadratic(masks, diff) / ev.quadratic(masks, den)
            change.update(four=gain.mean(), share4=(gain > 1e-12).mean())
        drop = 1 - np.eye(len(den))
        loo = ev.quadratic(drop, diff) / ev.quadratic(drop, den)
        rows.append(
            dict(
                period=name,
                model=key,
                auc=metrics["pooled"],
                fixed12=metrics["sparse12"],
                daily=metrics["daily"],
                min_loo=loo.min(),
                max_loo=loo.max(),
                **change,
            )
        )
    return rows


def alternate(k, day, panel):
    block = panel[panel.date_enc.between(k, k + 49)]
    ids = block.date_enc.to_numpy() - k
    cache = CACHE / f"offset_{k}.npz"
    if not cache.exists():
        expert = stock.fit_stock_models(
            panel[panel.date_enc <= k - 2], block.drop(columns="label"), k, include_global=False
        )
        np.savez_compressed(
            cache,
            up=stock.unit(expert["up"], ids),
            down=stock.unit(expert["down"], ids),
            dates=block.date_enc.to_numpy(),
            labels=block.label.to_numpy(),
        )
    with np.load(cache) as f:
        u, v = f["up"], f["down"]
        np.testing.assert_array_equal(f["labels"], block.label)
        np.testing.assert_array_equal(f["dates"], block.date_enc)
    b = robustness.offset_base(block, k)
    x, s = daily_input(ids + k, b, u, v, day.loc[k : k + 49, "breadth"])
    return x, s, ids + k, block.label.to_numpy()


def evaluate():
    CACHE.mkdir(exist_ok=True, parents=True)
    day = dm.table(True)
    historical_oof = calibration_table(day)
    panel = stock.rows(274)
    blocks, fits = [], []
    old = pd.read_csv(dm.OUT / "gate_folds.csv")
    for key, (origin, a, b) in dm.BLOCKS.items():
        x, s, dates, y = historical(origin, a, b, day)
        scores, fit = variants(historical_oof.loc[: origin - 2], x, s, dates)
        results = period(scores, dates, y, key)
        ref = old[(old.model == "market") & (old.period == key)].iloc[0]
        np.testing.assert_allclose(results[0]["auc"], ref.pooled, rtol=0, atol=1e-9)
        blocks.extend(results)
        fits.extend([dict(period=key, **v) for v in fit])
        print(key, "evaluated", flush=True)
    for k in (75, 125, 175, 225):
        x, s, dates, y = alternate(k, day, panel)
        scores, fit = variants(historical_oof.loc[: k - 2], x, s, dates)
        key = "offset_" + str(k)
        blocks.extend(period(scores, dates, y, key))
        fits.extend([dict(period=key, **v) for v in fit])
        print(key, "evaluated", flush=True)
    results = pd.DataFrame(blocks)
    aggregated = []
    for model, g in results.groupby("model"):
        t = g[g.period.isin(review.PRIMARY)]
        o = g[g.period.str.startswith("offset_")]
        frozen = g[g.period == "frozen"].iloc[0]
        val = g[g.period == "validation"].iloc[0]
        info = dict(
            model=model,
            rolling=t.pooled.mean(),
            sparse=t.sparse12.mean(),
            four=t.four.mean(),
            frozen=frozen.sparse12,
            validation=val.pooled,
            wins=(t.pooled > 0).sum(),
            sparse_wins=(t.sparse12 > 0).sum(),
            offset=o.pooled.mean(),
            offset_sparse=o.sparse12.mean(),
            worst_loo=t.min_loo.min(),
        )
        info["checks"] = bool(
            min(info[x] for x in ("rolling", "sparse", "four", "frozen", "validation")) > 0
            and min(info["wins"], info["sparse_wins"]) >= 2
        )
        aggregated.append(info)
    summary = pd.DataFrame(aggregated).set_index("model")
    dm.save_csv(results, "folds.csv", OUT)
    dm.save_csv(pd.DataFrame(fits), "calibration.csv", OUT)
    dm.save_csv(summary, "summary.csv", OUT, index=True)
    dm.save_json(
        RECORD,
        dict(
            protocol=export.sha256(OUT / "protocol.md"),
            reference=BASE,
            train_oof=historical_oof.shape[0],
            summary=summary.to_dict("index"),
        ),
    )
    print(summary.round(6).to_string())
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        evaluate()
