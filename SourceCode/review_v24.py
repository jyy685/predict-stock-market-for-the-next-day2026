"""Evaluate V24 on locked rolling windows. Validation follows a frozen Train run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as v12
import market_evaluation as ev
import pair_market_v24 as pm

OUT = Path("Results/V24")
CACHE = Path("outputs/v24")
RECORD = Path("experiments/pair_market_v24.json")
REFERENCE = "V21"
PRIMARY = ["100", "150", "200"]
SHIFTS = ["offset_75", "offset_125", "offset_175"]
TRAIN = {"100": (100, 100, 149), "150": (150, 150, 199), "200": (200, 200, 249),
         "frozen": (100, 150, 249),
         **{f"offset_{k}": (k, k, min(k+49, 249)) for k in [75, 125, 175, 225]}}
VALIDATION = {"validation": (250, 250, 274)}
METRICS = ["pooled", "daily", "cross", "sparse12", "sparse6", "sparse9", "far", "short",
           "far_close", "far_middle", "far_large", "short_close", "short_middle", "short_large"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def peak_mib():
    mem = psutil.Process().memory_info()
    return int(max(getattr(mem, "peak_wset", mem.rss), getattr(mem, "peak_pagefile", 0))/2**20)


def categories(days, rate):
    gap = abs(np.subtract.outer(days, days))
    diff = abs(np.subtract.outer(rate, rate))
    intervals = {"short": (gap>0)&(gap<12), "far": gap>=12}
    differences = {"close": diff<=0.1, "middle": (diff>0.1)&(diff<0.3), "large": diff>=0.3}
    cells = {t+"_"+k: mask&value for t, mask in intervals.items() for k, value in differences.items()}
    np.testing.assert_array_equal(sum(cells.values()), gap>0)
    return {**intervals, **cells}


def check_archive(period, numbers):
    if period == "offset_225":
        return
    table = pd.read_csv("Results/V21/folds.csv")
    old = table[(table.reference=="V12")&(table.period==period)&(table.model=="V21")].iloc[0]
    np.testing.assert_allclose([numbers["pooled"], numbers["daily"], numbers["sparse12"]],
                               [old.auc, old.daily_auc, old.fixed12], rtol=0, atol=1e-9)


def run_period(period, origin, model, day, keys):
    first, last = int(day.index.min()), int(day.index.max())
    shift = model.shifts(day)
    np.testing.assert_array_equal(shift.index, np.arange(first, last+1))
    dates, y, raw = pm.aligned(period, origin, first, last, keys)
    ids = dates-first
    n = np.bincount(ids)
    positives = np.bincount(ids, weights=y)
    p = positives/n
    masks = categories(day.index.to_numpy(), p)
    loo = np.ones((len(day), len(day)))-np.eye(len(day))
    four = v12.sparse_four() if len(day)==50 else None
    shifts = {REFERENCE: np.zeros(len(day)), **{k: shift[k].to_numpy() for k in shift}}
    records, groups = [], []
    for name, delta in shifts.items():
        if np.max(abs(delta))>pm.CAP+1e-10:
            raise ValueError("Shift exceeds the prespecified cap")
        score = raw+delta[ids]
        info, wins, pairs, levels, daily = ev.block_metrics(y, dates, score)
        for key, mask in masks.items():
            if not mask.any():
                info[key] = np.nan
                continue
            info[key] = wins[mask].sum()/pairs[mask].sum()
            groups.append(dict(period=period, model=name, group=key, date_pairs=int(mask.sum()//2),
                               stock_pairs=int(pairs[mask].sum()), auc=info[key]))
        if name == REFERENCE:
            ref, matrix, previous, reference_level = info, wins, daily, levels
            check_archive(period, info)
            denominator = ev.quadratic(loo, pairs)
            if four is not None:
                normalizer = ev.quadratic(four, pairs)
        np.testing.assert_allclose(levels-reference_level, delta, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(daily, previous)
        diff = wins-matrix
        np.testing.assert_array_equal(diff.diagonal(), 0)
        leave = ev.quadratic(loo, diff)/denominator
        row = dict(period=period, model=name, origin=origin, trained_until=origin-2,
                   n_rows=len(y), days=len(day), **info,
                   shift_sd=delta.std(), shift_max=abs(delta).max(),
                   min_loo=leave.min(), max_loo=leave.max())
        row.update({"gain_"+k: info[k]-ref[k] for k in METRICS})
        if four is not None:
            gain = ev.quadratic(four, diff)/normalizer
            row.update(gain_four=gain.mean(), positive_four=(gain>1e-12).mean())
        records.append(row)
    # These are diagnostics, not model inputs. The base levels were held out.
    daily_table = shift.assign(V21=reference_level, period=period, rate=p, n=n).reset_index()
    return pd.DataFrame(records), pd.DataFrame(groups), daily_table


def aggregate(frame):
    rows = []
    for name, data in frame.groupby("model", sort=False):
        g = data.set_index("period")
        main = g.loc[PRIMARY]
        fields = ["pooled", "daily", "cross", "sparse12", "far", "gain_four", "positive_four",
                  *["gain_"+k for k in METRICS]]
        row = dict(model=name, **main[fields].mean().to_dict(),
                   wins=int((main.gain_pooled>1e-12).sum()),
                   sparse_wins=int((main.gain_sparse12>1e-12).sum()),
                   far_wins=int((main.gain_far>1e-12).sum()),
                   min_loo=(main.gain_pooled.sum()+(main.min_loo-main.gain_pooled).min())/3,
                   max_loo=(main.gain_pooled.sum()+(main.max_loo-main.gain_pooled).max())/3)
        for key in ["pooled", "sparse12", "far"]:
            row["frozen_"+key] = g.loc["frozen", "gain_"+key]
            row["shift_"+key] = g.loc[SHIFTS, "gain_"+key].mean()
        targets = ["gain_pooled", "gain_sparse12", "gain_far", "gain_four", "frozen_sparse12"]
        row["train_pass"] = bool(min(row[q] for q in targets)>1e-12 and min(row["wins"], row["sparse_wins"])>=2)
        if "validation" in g.index:
            val = g.loc["validation"]
            row.update({"val_"+k: val["gain_"+k] for k in ["pooled", "sparse12", "far", "daily"]})
            row["pass"] = bool(row["train_pass"] and row["val_pooled"]>1e-12)
            row["candidate"] = bool(name in pm.CANDIDATES and row["pass"])
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(validation=False):
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    stamp = {"design": sha(OUT/"protocol.md"), "model": sha(pm.__file__), "review": sha(__file__)}
    if validation:
        locked = json.loads(RECORD.read_text(encoding="utf-8"))
        if stamp != locked["sha256"] or sha(OUT/"train.csv") != locked["train_digest"]:
            raise ValueError("Run the matching Train phase before validation")
    train, known = pm.history("Train")
    if validation:
        observed, keys = pm.history("Validation")
    else:
        observed, keys = train, known
    fits, records, daily, groups, coeffs, models = [], [], [], [], [], {}
    for key, (origin, first, last) in (VALIDATION if validation else TRAIN).items():
        if origin not in models:
            model = pm.fit_prefix(origin, train, known)
            models[origin] = model
            fits.extend(model.audit)
            for name, coef in model.coefficients.items():
                coeffs.append(dict(origin=origin, model=name, **dict(zip(pm.COLS, coef)),
                                   bias=model.bias if name=="ridge" else 0.0))
        fold, cats, shifts = run_period(key, origin, models[origin], observed.loc[first:last], keys)
        records.append(fold)
        groups.append(cats)
        daily.append(shifts)
        print(key, "verified and evaluated, peak", peak_mib(), "MiB", flush=True)
    tables = dict(folds=pd.concat(records, ignore_index=True), groups=pd.concat(groups, ignore_index=True),
                  daily=pd.concat(daily, ignore_index=True), fits=pd.DataFrame(fits),
                  weights=pd.DataFrame(coeffs))
    if validation:
        for name, frame in tables.items():
            path = CACHE/("train_"+name+".csv")
            if sha(path) != locked["train_tables"][name]:
                raise ValueError("Train cache has changed")
            tables[name] = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        locked.update(validation=True, validation_end=248, val_peak_mib=peak_mib())
    else:
        locked = dict(sha256=stamp, reference=REFERENCE, validation=False, seed=pm.SEED,
                      candidates=pm.CANDIDATES, train_peak_mib=peak_mib(), windows=TRAIN,
                      early_fit_end=48, first_oof=50, cap=pm.CAP, noise=pm.NOISE, step=pm.STEP,
                      penalty=pm.PENALTY, train_tables={})
        for name, frame in tables.items():
            file = "train_"+name+".csv"
            dm.save_csv(frame, file, CACHE)
            locked["train_tables"][name] = sha(CACHE/file)
    summary = aggregate(tables["folds"])
    if not validation:
        dm.save_csv(summary, "train.csv", OUT)
        locked["train_digest"] = sha(OUT/"train.csv")
    for name, table in {**tables, "summary": summary}.items():
        dm.save_csv(table, name+".csv", OUT)
    locked.update(summary=json.loads(summary.to_json(orient="records", double_precision=12)))
    dm.save_json(RECORD, locked)
    fields = ["model", "gain_pooled", "gain_sparse12", "gain_four", "gain_far", "gain_far_large",
              "frozen_sparse12", "wins", "sparse_wins", "shift_pooled", "train_pass"]
    if validation:
        fields += ["val_pooled", "val_sparse12", "val_far", "candidate"]
    print(summary[fields].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        evaluate(parser.parse_args().validation)
