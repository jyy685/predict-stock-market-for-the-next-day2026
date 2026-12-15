"""V20 benchmark. Run the Train phase first, then --validation without changing the model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as historical
import market_evaluation as ev
import neutral_v20 as n

OUT = Path("Results/V20")
CACHE = Path("outputs/v20")
RECORD = Path("experiments/neutral_v20.json")
BENCHMARK = "nongraph"
PRIMARY = ["100", "150", "200"]
SHIFT = ["offset_75", "offset_125", "offset_175"]
TRAIN = {
    "100": (100, 100, 149), "150": (150, 150, 199), "200": (200, 200, 249),
    "frozen": (100, 150, 249),
    **{"offset_"+str(k): (k, k, min(249, k+49)) for k in [75, 125, 175, 225]},
}
VALIDATION = {"validation": (250, 250, 274)}
FIELDS = ["pooled", "daily", "sparse12", "sparse6", "sparse9", "cross"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def memory_mb():
    usage = psutil.Process().memory_info()
    return int(max(getattr(usage, "peak_wset", usage.rss), getattr(usage, "peak_pagefile", 0))/2**20)


def reference(period, obs, origin, y):
    """Verify ordered sample identities, historical labels and the V14 score archive."""
    a, b = obs.day.index.min(), obs.day.index.max()
    raw = Path("outputs/v10")/(("offset_" if period.startswith("offset_") else "baseline_")
                               +str(origin)+".parquet")
    ids = pd.read_parquet(raw, columns=["date_enc", "sample_id", "label"], use_threads=False,
                          filters=[("date_enc", ">=", int(a)), ("date_enc", "<=", int(b))])
    np.testing.assert_array_equal(ids.sample_id, obs.keys.sample_id)
    np.testing.assert_array_equal(ids.date_enc, obs.keys.date_enc)
    np.testing.assert_array_equal(ids.label, y)
    with np.load(n.CACHE/(period+".npz")) as file:
        d = file["date" if period == "early" else "dates"]
        mask = (d>=a)&(d<=b)
        np.testing.assert_array_equal(d[mask], ids.date_enc)
        np.testing.assert_array_equal(file["label"][mask], y)
        scores = {key: file[key][mask] for key in [BENCHMARK, "V12"]}
    return scores


def verify(period, key, metrics):
    if period == "offset_225" or period == "early":
        return  # 225 is intentionally truncated, unlike the V14 archive.
    source = "offset_folds.csv" if period.startswith("offset_") else "folds.csv"
    old = pd.read_csv(Path("Results/V14")/source)
    row = old[(old.period==period)&(old.model==key)].iloc[0]
    np.testing.assert_allclose([metrics["pooled"], metrics["daily"], metrics["sparse12"]],
                               [row.auc, row.daily_auc, row.fixed12], rtol=0, atol=1e-9)


def metrics(period, scores, obs, y):
    dates = obs.keys.date_enc.to_numpy()
    count = len(obs.day)
    masks = historical.sparse_four() if count == 50 else None
    drop = 1.0-np.eye(count)
    freq = dm.bootstrap_counts(count, n.SEED + int(dates[0]) + count)
    rate = np.bincount(obs.idx, weights=y)/obs.day.n.to_numpy()
    records, daily, boots = [], [], {}
    for key, score in scores.items():
        numbers, wins, den, levels, auc = ev.block_metrics(y, dates, score)
        if key in [BENCHMARK, "V12"]:
            verify(period, key, numbers)
        if key == BENCHMARK:
            ref = numbers
            ref_wins, ref_daily, ref_levels = wins, auc, levels
            miss = ((levels>0.0)!=(rate>0.5))
            errors = np.add.outer(miss.astype(int), miss.astype(int))
            loo_den, boot_den = ev.quadratic(drop, den), ev.quadratic(freq, den)
            if masks is not None:
                four_den = ev.quadratic(masks, den)
        if key == "V12":
            prior = numbers
        np.testing.assert_allclose(levels, ref_levels, rtol=0, atol=1e-9)
        diff = wins-ref_wins
        change = auc-ref_daily
        one_out = ev.quadratic(drop, diff)/loo_den
        boot = ev.quadratic(freq, diff)/boot_den
        slope = freq@change/count
        boots[key] = np.stack([boot, slope])
        row = dict(period=period, model=key, rows=len(y), dates=count, **numbers,
                   n_miss=miss.sum(), miss_gain=change[miss].mean(), hit_gain=change[~miss].mean(),
                   worst_gain=change.min(), worst_date=int(obs.day.index[change.argmin()]),
                   improved=int((change>1e-12).sum()), low=np.quantile(boot, 0.025),
                   high=np.quantile(boot, 0.975), loo_min=one_out.min(), loo_max=one_out.max(),
                   both_hit=diff[errors==0].sum()/den.sum(), both_miss=diff[errors==2].sum()/den.sum(),
                   one_miss=diff[errors==1].sum()/den.sum())
        row.update({"gain_"+k: numbers[k]-ref[k] for k in FIELDS})
        np.testing.assert_allclose(sum(row[k] for k in ["both_hit", "one_miss", "both_miss"]),
                                   row["gain_pooled"], rtol=0, atol=1e-12)
        if masks is not None:
            delta = ev.quadratic(masks, diff)/four_den
            row.update(gain_four=delta.mean(), positive_four=(delta>1e-12).mean())
        records.append(row)
        daily.append(pd.DataFrame(dict(period=period, model=key, date_enc=obs.day.index,
                                       daily=auc, gain=change, market=ref_levels, rate=rate,
                                       miss=miss, extreme=abs(rate-0.5)>=0.2)))
    for row in records:
        row.update({"v12_"+k: row[k]-prior[k] for k in FIELDS[:3]})
    return pd.DataFrame(records), pd.concat(daily, ignore_index=True), boots


def conditions(detail):
    rows = []
    for scope, periods in [("rolling", PRIMARY), ("frozen", ["frozen"]), ("shifts", SHIFT),
                           ("short", ["offset_225"]), ("validation", ["validation"])]:
        whole = detail[detail.period.isin(periods)]
        for name, group in whole.groupby("model", sort=False):
            for tag, keep in {
                "all": np.ones(len(group), bool), "hit": ~group.miss, "miss": group.miss,
                "extreme_miss": group.miss & group.extreme, "extreme_hit": (~group.miss) & group.extreme,
                "up": group.rate>0.5, "down": group.rate<=0.5,
                "miss_up": group.miss & (group.rate>0.5), "miss_down": group.miss & (group.rate<=0.5),
            }.items():
                sub = group[keep]
                if not len(sub):
                    continue
                rows.append(dict(scope=scope, model=name, group=tag, days=len(sub),
                                 daily=sub.daily.mean(), gain=sub.gain.mean(),
                                 positive=(sub.gain>1e-12).sum(), min_gain=sub.gain.min(),
                                 worst_auc=sub.daily.min(), worst_date=int(sub.date_enc.loc[sub.gain.idxmin()]),
                                 corr=float(sub.daily.corr(sub.rate)) if len(sub)>1 else np.nan))
    return pd.DataFrame(rows)


def summarize(folds, detail, boots):
    output = []
    for model, f in folds.groupby("model", sort=False):
        g = f.set_index("period")
        r = g.loc[PRIMARY]
        b = detail[(detail.period.isin(PRIMARY)) & (detail.model==model)]
        simulated = np.mean([boots[p][model] for p in PRIMARY], axis=0)
        cols = ["pooled", "daily", "sparse12", "gain_pooled", "gain_daily", "gain_sparse12",
                "gain_four", "v12_pooled", "v12_daily", "v12_sparse12", "both_hit", "one_miss", "both_miss"]
        row = dict(model=model, **r[cols].mean().to_dict(),
                   wins=int((r.gain_pooled>1e-12).sum()), sparse_wins=int((r.gain_sparse12>1e-12).sum()),
                   miss=b.gain[b.miss].mean(), hit=b.gain[~b.miss].mean(),
                   extreme_miss=b.gain[b.miss&b.extreme].mean(), miss_wins=int((b.gain[b.miss]>1e-12).sum()),
                   worst_day=b.daily.min(), worst_gain=b.gain.min(),
                   low=np.quantile(simulated[0], 0.025), high=np.quantile(simulated[0], 0.975),
                   daily_low=np.quantile(simulated[1], 0.025), daily_high=np.quantile(simulated[1], 0.975),
                   loo_min=(r.gain_pooled.sum()+(r.loo_min-r.gain_pooled).min())/3,
                   frozen_sparse=g.loc["frozen", "gain_sparse12"],
                   shift_pooled=g.loc[SHIFT].gain_pooled.mean(), shift_daily=g.loc[SHIFT].gain_daily.mean(),
                   shift_sparse=g.loc[SHIFT].gain_sparse12.mean())
        keys = ["gain_pooled", "gain_daily", "gain_sparse12", "gain_four", "frozen_sparse", "miss"]
        row["train_checks"] = bool(min(row["wins"], row["sparse_wins"]) >= 2
                                   and min(row[k] for k in keys)>1e-12)
        output.append(row)
    return pd.DataFrame(output)


def evaluate(include_validation=False):
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    stamp = {"protocol": digest(OUT/"protocol.md"), "model": digest(n.__file__),
             "evaluator": digest(__file__)}
    if include_validation:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        if record["sha256"] != stamp or record["train_digest"] != digest(OUT/"train.csv"):
            raise RuntimeError("Train phase has not been reproduced with this exact design")
    past, y = n.read_history()
    if include_validation:
        future, labels = n.read_history("Validation")
    else:
        future, labels = past, y
    folds, days, models, fits, weights, boots = [], [], {}, [], [], {}
    windows = VALIDATION if include_validation else TRAIN
    for period, (origin, first, last) in windows.items():
        if origin not in models:
            train = past.cut(0, origin-2)
            model = n.NeutralRanker.fit(train, y[train.keys.index], origin)
            models[origin] = model
            fits.append(model.audit)
            weights.append(pd.DataFrame(model.weights, columns=n.NAMES).assign(
                feature=n.FEATURES, origin=origin))
        model = models[origin]
        obs = future.cut(first, last)
        target = labels[obs.keys.index]
        scores = reference(period, obs, origin, target)
        external = obs.keys[["sample_id", "date_enc"]].assign(nongraph=scores[BENCHMARK])
        frame = model.predict(obs, external, controls=True)
        np.testing.assert_array_equal(frame.sample_id, obs.keys.sample_id)
        scores.update({key: frame[key].to_numpy() for key in frame if key not in n.KEYS})
        np.savez_compressed(CACHE/(period+".npz"), date=obs.keys.date_enc.to_numpy(), stock=obs.keys.Stk_enc.to_numpy(),
                            **{key: scores[key] for key in [BENCHMARK, "V12", *n.CANDIDATES, "standalone"]})
        metrics_now, daily, boots[period] = metrics(period, scores, obs, target)
        folds.append(metrics_now)
        days.append(daily)
        print(period, "complete", memory_mb(), "MiB peak", flush=True)
    df, detail = pd.concat(folds, ignore_index=True), pd.concat(days, ignore_index=True)
    fit_table, weights_table = pd.concat(fits, ignore_index=True), pd.concat(weights, ignore_index=True)
    if not include_validation:
        summary = summarize(df, detail, boots)
        dm.save_csv(summary, "train.csv", OUT)
        record = dict(sha256=stamp, train_digest=digest(OUT/"train.csv"), seed=n.SEED,
                      reference=BENCHMARK, candidates=n.CANDIDATES, validation=False,
                      periods=TRAIN, penalty=n.L2, risk=n.RISK, mix=n.MIX, train_peak_mib=memory_mb())
        for obj, name in [(df, "train_folds"), (detail, "train_daily"), (fit_table, "train_fits"),
                          (weights_table, "train_weights")]:
            dm.save_csv(obj, name+".csv", CACHE)
    else:
        summary = pd.read_csv(OUT/"train.csv")
        validation = df[["model", "gain_pooled", "gain_daily", "gain_sparse12", "miss_gain",
                         "hit_gain", "worst_gain", "v12_pooled", "v12_daily", "v12_sparse12"]]
        validation = validation.rename(columns={k: "val_"+k for k in validation if k!="model"})
        summary = summary.merge(validation, on="model", validate="one_to_one")
        summary["checks"] = summary.train_checks & (summary.val_gain_pooled>1e-12) & (summary.val_miss_gain>1e-12)
        summary["candidate"] = summary.model.isin(n.CANDIDATES) & summary.checks
        record.update(validation=True, validation_span=VALIDATION, validation_peak_mib=memory_mb())
        df, detail, fit_table, weights_table = [
            pd.concat([pd.read_csv(CACHE/("train_"+key+".csv")), part], ignore_index=True)
            for key, part in [("folds", df), ("daily", detail), ("fits", fit_table), ("weights", weights_table)]
        ]
    for part, name in [(df, "folds"), (detail, "daily"), (fit_table, "fits"),
                       (weights_table, "weights"), (conditions(detail), "conditions"), (summary, "summary")]:
        dm.save_csv(part, name+".csv", OUT)
    record.update(summary=json.loads(summary.to_json(orient="records", double_precision=12)))
    dm.save_json(RECORD, record)
    cols = ["model", "gain_pooled", "gain_daily", "gain_sparse12", "miss", "extreme_miss",
            "frozen_sparse", "shift_pooled", "train_checks"]
    if include_validation:
        cols += ["val_gain_pooled", "val_gain_daily", "val_gain_sparse12", "val_miss_gain", "checks"]
    print(summary[cols].round(6).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        evaluate(cli.parse_args().validation)
