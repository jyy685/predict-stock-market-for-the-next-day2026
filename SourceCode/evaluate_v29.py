"""Date-paired evaluation of conditional flat-price models. No Test input."""

import argparse
import json
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v12 as v12
import evaluate_v25 as ev
import hurdle_v29 as h
import market_evaluation as metrics
import market_export as export
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

OUT = h.OUT
CANDIDATE = "hurdle"
REF = ev.REFERENCE


def evaluate(y, dates, key, scores):
    rows = []
    draws = {}
    days = []
    unique = np.unique(dates).astype(np.int64)
    delta = np.abs(np.subtract.outer(unique, unique))
    n = len(unique)
    loo = 1 - np.eye(n)
    boots = dm.bootstrap_counts(n, dm.SEED + int(unique[0]) + n)
    for k, s in scores.items():
        vals, wins, den, _, daily = metrics.block_metrics(y, dates, s)
        if k == REF:
            baseline = vals
            anchor = wins
            old = daily
        diff = wins - anchor
        far = delta >= 12
        other = far & (delta % 12 != 0)
        sparse = metrics.quadratic(loo, diff) / metrics.quadratic(loo, den)
        draws[k] = metrics.quadratic(boots, diff) / metrics.quadratic(boots, den)
        days.extend(
            dict(period=key, model=k, date_enc=dt, auc=val, change=val - prev)
            for dt, val, prev in zip(unique, daily, old, strict=True)
        )
        row = dict(
            period=key,
            model=k,
            auc=vals["pooled"],
            daily_auc=vals["daily"],
            daily_wins=int((daily - old > 1e-12).sum()),
            distant=diff[far].sum() / den[far].sum(),
            other=diff[other].sum() / den[other].sum(),
            within=diff.trace() / den.sum(),
            cross=(diff.sum() - diff.trace()) / den.sum(),
            worst_delete=sparse.min(),
            best_delete=sparse.max(),
            **{v: vals[v] - baseline[v] for v in ("daily", "pooled", "sparse12")},
        )
        if n == 50:
            sample = v12.sparse_four()
            z = metrics.quadratic(sample, diff) / metrics.quadratic(sample, den)
            row.update(four=z.mean(), win4=(z > 1e-12).mean())
        rows.append(row)
    return rows, draws, days


def stratify(y, obs, key, p, scores):
    stat = []
    ids = obs.date_enc.to_numpy()
    # Only within-day comparisons. Exclude prices with no resolved grid.
    ok = (obs.tick_unresolved == 0) & (obs.tick_log > 0) & (obs.v_missing == 0)
    t = obs.tick_log.where(ok).groupby(obs.date_enc).rank(pct=True).fillna(2).to_numpy()
    bands = np.minimum(2, (t * 3).astype(int))
    for d in np.unique(ids):
        for band in range(3):
            mask = (ids == d) & (bands == band) & (t <= 1)
            if len(np.unique(y[mask])) < 2:
                continue
            item = dict(
                period=key,
                date_enc=d,
                band=band,
                n=int(mask.sum()),
                proxy_probability=p[mask].mean(),
                rate=y[mask].mean(),
            )
            for m in (REF, CANDIDATE, "move", "binary"):
                item[m] = roc_auc_score(y[mask], scores[m][mask])
            stat.append(item)
    return stat


def summarize(frame, draws, validation):
    table = ev.summarize(frame, draws, validation).drop(columns=["train_pass", "passed"], errors="ignore")
    for k in table.model:
        sel = frame.loc[frame.model == k].set_index("period")
        row = table.model == k
        table.loc[row, "daily_wins"] = sel.loc[ev.PRIMARY, "daily_wins"].sum()
        table.loc[row, "daily_folds"] = (sel.loc[ev.PRIMARY, "daily"] > 0).sum()
        table.loc[row, "frozen_all"] = sel.loc["frozen", "pooled"]
        table.loc[row, "frozen_daily"] = sel.loc["frozen", "daily"]
        table.loc[row, "offset_daily"] = sel.loc[ev.ALTERNATE, "daily"].mean()
        if validation:
            table.loc[row, "val_daily"] = sel.loc["validation", "daily"]
            table.loc[row, "val_delete_min"] = sel.loc["validation", "worst_delete"]
    table = table.set_index("model")

    def cond(r):
        return bool(
            min(
                r[k]
                for k in [
                    "rolling",
                    "sparse",
                    "four",
                    "daily",
                    "offset",
                    "offset_daily",
                    "frozen_daily",
                    "frozen_all",
                ]
            )
            > 0
            and r.daily_folds >= 2
            and (r["rolling"] >= table.loc["binary", "rolling"] or r.daily >= table.loc["binary", "daily"])
        )

    table["train_pass"] = table.apply(cond, axis=1)
    return table.reset_index()


def execute(validation=False):
    h.CACHE.mkdir(parents=True, exist_ok=True)
    config = [Path(h.__file__), Path(__file__), OUT / "protocol.md"]
    locked = {p.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(p) for p in config}
    if validation:
        if locked != json.loads((OUT / "lock.json").read_text(encoding="utf-8")):
            raise ValueError("Hurdle code changed after training")
        if not pd.read_csv(OUT / "train.csv").set_index("model").loc[CANDIDATE, "train_pass"]:
            raise ValueError("Train period did not pass")
    train = h.historical("Train")
    all_data = pd.concat([train, h.historical("Validation")], ignore_index=True) if validation else train
    periods = ev.TRAIN_PERIODS + (ev.VALID_PERIODS if validation else [])
    results = []
    day_table = []
    strat = []
    draws = []
    fit_data = []
    for k in sorted({ev.PERIODS[key][0] for key in periods}):
        models, info = h.fit(train.loc[train.date_enc <= k - 2], k)
        fit_data.append(info)
        for key in periods:
            origin, start, end = ev.PERIODS[key]
            if origin != k:
                continue
            obs = all_data.loc[all_data.date_enc.between(start, end)].copy()
            d, y, base = ev.archive(key)
            np.testing.assert_array_equal(obs.date_enc, d)
            np.testing.assert_array_equal(obs.pop("label"), y)
            predictions, p = h.apply(models, obs, base, k)
            sc = {REF: base, **predictions}
            rows, sims, days = evaluate(y, d, key, sc)
            results.extend(rows)
            day_table.extend(days)
            strat.extend(stratify(y, obs, key, p, sc))
            if key in ev.PRIMARY:
                draws.append(sims)
            np.savez_compressed(h.CACHE / (key + ".npz"), date=d, label=y, flat=p, **sc)
            print(
                key, {f: round(float(rows[1][f]), 7) for f in ("pooled", "daily", "sparse12")}, flush=True
            )
        del models
    frame = pd.DataFrame(results)
    avg = summarize(frame, draws, validation)
    print(avg.round(6).to_string(index=False))
    if not validation:
        dm.save_csv(avg, "train.csv", OUT)
        dm.save_json(OUT / "lock.json", locked)
    else:
        check = pd.read_csv(OUT / "train.csv")
        pd.testing.assert_frame_equal(avg[check.columns], check, check_exact=False, rtol=1e-8, atol=1e-9)
    for filename, data in [
        ("folds", frame),
        ("days", pd.DataFrame(day_table)),
        ("price_groups", pd.DataFrame(strat)),
        ("summary", avg),
        ("training", pd.DataFrame(fit_data)),
    ]:
        dm.save_csv(data, filename + ".csv", OUT)
    dm.save_json(
        h.LOG,
        dict(
            sha256=locked,
            version=29,
            reference=REF,
            features=h.INPUTS,
            primary=CANDIDATE,
            validation=validation,
            train_pass=bool(avg.set_index("model").loc[CANDIDATE, "train_pass"]),
            periods={key: ev.PERIODS[key] for key in periods},
            final_fit=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=3):
        execute(parser.parse_args().validation)
