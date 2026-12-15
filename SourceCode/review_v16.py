"""V16 historical benchmark. Run from the project root with Python -B."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as review
import market_evaluation as ev
import sensitivity_v16 as s
import width_v13 as width

OUT = Path("Results/V16")
CACHE = Path("outputs/v16")
RECORD = Path("experiments/sensitivity_v16.json")
BASE = "V12"
PRIMARY = ["100", "150", "200"]
ORIGINS = {"100": (100, 100, 149), "150": (150, 150, 199),
           "200": (200, 200, 249), "frozen": (100, 150, 249), "validation": (250, 250, 274)}
CANDIDATES = ["raw_full", "mix_full"]
KEYS = ["pooled", "daily", "sparse12", "cross", "sparse6", "sparse9"]
SAVE = [BASE, "raw_day", "raw_full", "mix_full", "mix_common", "mix_plain", "mix_half"]


def reference(obs, y, origin, offset=False):
    """Check the actual ordered sample IDs behind the V12 expert arrays."""
    a, b = map(int, (obs.day.index.min(), obs.day.index.max()))
    filename = ("offset" if offset else "baseline") + f"_{origin}.parquet"
    ref = pd.read_parquet(Path("outputs/v10") / filename,
                          columns=["date_enc", "sample_id", "label", "v6c_trend"],
                          filters=[("date_enc", ">=", a), ("date_enc", "<=", b)], use_threads=False)
    np.testing.assert_array_equal(obs.keys.sample_id, ref.sample_id)
    np.testing.assert_array_equal(obs.keys.date_enc, ref.date_enc)
    np.testing.assert_array_equal(y, ref.label)
    if offset:
        with np.load(Path("outputs/v13") / f"offset_{origin}.npz") as f:
            mask = (f["dates"] >= a) & (f["dates"] <= b)
            dates, labels = f["dates"][mask], f["labels"][mask]
            _, score = width.daily_input(dates, ref.v6c_trend.to_numpy(), f["up"][mask],
                                         f["down"][mask], obs.day.breadth)
    else:
        day = obs.day.assign(positives=np.bincount(obs.idx, weights=y))
        _, score, dates, labels = width.historical(origin, a, b, day)
        filename = "early.npz" if origin == 50 else f"experts_{origin}.npz"
        with np.load(Path("outputs/v12") / filename) as f:
            mask = (f["date"] >= a) & (f["date"] <= b)
            score_key = "V8-B" if origin == 50 else "base"
            np.testing.assert_array_equal(f[score_key][mask], ref.v6c_trend.to_numpy())
    np.testing.assert_array_equal(dates, obs.keys.date_enc)
    np.testing.assert_array_equal(labels, y)
    return score


def save_frame(df, name):
    dm.save_csv(df, name, out=OUT)


def measure(period, obs, y, scores):
    dates = obs.keys.date_enc.to_numpy()
    n = len(obs.day)
    masks = review.sparse_four() if n == 50 else None
    counts = dm.bootstrap_counts(n, s.SEED + int(dates[0]) + n)
    drop = np.ones((n, n)) - np.eye(n)
    rows, uncertainty, diagnostics = [], {}, []
    for key, vector in scores.items():
        info, wins, pairs, level, daily = ev.block_metrics(y, dates, vector)
        if key == BASE:
            old, ref, ref_day, ref_level = info, wins, daily, level
            count_den = ev.quadratic(counts, pairs)
            drop_den = ev.quadratic(drop, pairs)
            if masks is not None:
                sparse_den = ev.quadratic(masks, pairs)
            if period in ORIGINS:
                saved = pd.read_csv("Results/V12/gate_folds.csv").query("model=='market'")
                wanted = saved.set_index("period").loc[period]
                np.testing.assert_allclose([info[k] for k in KEYS], wanted[KEYS].to_numpy(float),
                                           rtol=0, atol=1e-9)
        diff = wins - ref
        daily_diff = daily - ref_day
        loo = ev.quadratic(drop, diff) / drop_den
        rng = ev.quadratic(counts, diff) / count_den
        rng_daily = counts @ daily_diff / n
        uncertainty[key] = (rng, rng_daily)
        delta = {"delta_"+k: info[k]-old[k] for k in KEYS}
        same = diff.trace()/pairs.sum()
        cross = (diff.sum()-diff.trace())/pairs.sum()
        np.testing.assert_allclose(same+cross, delta["delta_pooled"], rtol=0, atol=1e-12)
        row = dict(period=period, model=key, n_rows=len(y), n_dates=n, **info, **delta,
                   same_contribution=same, cross_contribution=cross,
                   improved_days=int((daily_diff > 1e-12).sum()),
                   worst_delta=daily_diff.min(), loo_min=loo.min(), loo_max=loo.max(),
                   low=np.quantile(rng, 0.025), high=np.quantile(rng, 0.975))
        if masks is not None:
            four = ev.quadratic(masks, diff) / sparse_den
            row.update(delta4=four.mean(), share4=(four>1e-12).mean())
        rows.append(row)
        data = pd.DataFrame(dict(date_enc=obs.day.index, period=period, model=key, daily=daily,
                                 delta_daily=daily_diff, rate=np.bincount(obs.idx, weights=y)/obs.day.n,
                                 raw_level=level, v12_level=ref_level))
        diagnostics.append(data)
    return rows, uncertainty, pd.concat(diagnostics, ignore_index=True)


def summary(frame, uncertainty):
    built = []
    for name, g in frame.groupby("model", sort=False):
        g = g.set_index("period")
        rolling = g.loc[PRIMARY]
        frozen = g.loc["frozen"]
        boot = np.mean([uncertainty[fold][name] for fold in PRIMARY], axis=0)
        agg = dict(model=name, pooled=rolling.pooled.mean(), daily=rolling.daily.mean(),
                   sparse12=rolling.sparse12.mean(), delta_pooled=rolling.delta_pooled.mean(),
                   delta_daily=rolling.delta_daily.mean(), delta_sparse12=rolling.delta_sparse12.mean(),
                   delta4=rolling.delta4.mean(), wins=(rolling.delta_pooled>1e-12).sum(),
                   sparse_wins=(rolling.delta_sparse12>1e-12).sum(),
                   daily_wins=(rolling.delta_daily>1e-12).sum(),
                   frozen_pooled=frozen.delta_pooled, frozen_daily=frozen.delta_daily,
                   frozen_sparse12=frozen.delta_sparse12, improved_days=rolling.improved_days.sum(),
                   worst_delta=rolling.worst_delta.min(),
                   same=rolling.same_contribution.mean(), cross=rolling.cross_contribution.mean(),
                   low=np.quantile(boot[0], 0.025), high=np.quantile(boot[0], 0.975),
                   daily_low=np.quantile(boot[1], 0.025), daily_high=np.quantile(boot[1], 0.975),
                   loo_min=(rolling.delta_pooled.sum() + (rolling.loo_min-rolling.delta_pooled).min())/3,
                   loo_max=(rolling.delta_pooled.sum() + (rolling.loo_max-rolling.delta_pooled).max())/3)
        agg["train_checks"] = bool(
            min(agg[k] for k in ["delta_pooled", "delta_daily", "delta_sparse12", "delta4",
                                  "frozen_sparse12"]) > 1e-12 and min(agg["wins"], agg["sparse_wins"]) >= 2)
        if "validation" in g.index:
            val = g.loc["validation"]
            agg.update(val_pooled=val.delta_pooled, val_daily=val.delta_daily,
                       val_sparse12=val.delta_sparse12, val_worst=val.worst_day,
                       passes=agg["train_checks"] and val.delta_pooled > 1e-12)
        built.append(agg)
    return pd.DataFrame(built)


def get_fit(panel, y, origin, stock_l2=s.STOCK_L2):
    train = panel.cut(0, origin-2)
    return s.Sensitivity.fit(train, y[train.keys.index], origin, stock_l2)


def evaluate(validation=False):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    data, y = s.read_panels(validation)
    fits, blocks, days, uncertainty, details, slopes = {}, [], [], {}, [], []
    for period, (origin, first, last) in ORIGINS.items():
        if period == "validation" and not validation:
            continue
        if origin not in fits:
            fits[origin] = get_fit(data, y, origin)
            for key, coef in zip(s.BANDS, fits[origin].fixed):
                slopes.append(pd.DataFrame(dict(origin=origin, state=key, variable=s.FEATURES, weight=coef)))
        model = fits[origin]
        obs = data.cut(first, last)
        features = model.components(obs)
        raw = s.independent(model, obs, features)
        # Independent scores exist in full before reading any saved predictions.
        truth = y[obs.keys.index]
        base = reference(obs, truth, origin)
        scores = {BASE: base, **raw, **s.corrected(base, obs.idx, features)}
        details.append(dict(period=period, origin=origin, train_last=int(model.day.index.max()),
                            n_train=int(model.day.n.sum()), n_ids=len(model.names),
                            known=float(features["known"].mean()), amp_sd=features["amp"].std(),
                            stock_level_sd=model.effects[:, 0].std(),
                            stock_direction_sd=model.effects[:, 1].std(),
                            stock_asym_sd=model.effects[:, 2].std()))
        np.savez_compressed(CACHE / f"scores_{period}.npz", date=obs.keys.date_enc.to_numpy(),
                            stock=obs.stk, **{k: scores[k] for k in SAVE})
        rows, uncertainty[period], daily = measure(period, obs, truth, scores)
        days.append(daily)
        blocks.extend(rows)
        print(period, "historical scores verified and measured", flush=True)
    frame = pd.DataFrame(blocks)
    result = summary(frame, uncertainty)
    all_days = pd.concat(days, ignore_index=True)
    save_frame(frame, "folds.csv")
    save_frame(result, "summary.csv")
    save_frame(all_days, "daily.csv")
    save_frame(pd.DataFrame(details), "fits.csv")
    save_frame(pd.concat(slopes, ignore_index=True), "fixed_effects.csv")
    cfg = dict(protocol_sha256=hashlib.sha256((OUT/"protocol.md").read_bytes()).hexdigest(),
               design="Historical only, fixed coefficients, equal days, three states",
               inputs=s.FIELDS + s.LAGS, fixed_penalty=s.FIXED_L2.tolist(),
               id_penalty=s.STOCK_L2.tolist(), seed=s.SEED, controls=["reverse", "shuffle_id"],
               candidates=CANDIDATES, reference=BASE, validation=validation,
               periods=[k for k in uncertainty], bootstrap=dict(block=5, reps=3000),
               summary=json.loads(result.to_json(orient="records", double_precision=12)))
    dm.save_json(RECORD, cfg)
    cols = ["model", "delta_pooled", "delta_daily", "delta_sparse12", "delta4",
            "wins", "sparse_wins", "frozen_sparse12", "train_checks"]
    if validation:
        cols += ["val_pooled", "val_daily", "val_sparse12", "passes"]
    print(result[cols].round(6).to_string(index=False))
    return frame, result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        evaluate(cli.parse_args().validation)
