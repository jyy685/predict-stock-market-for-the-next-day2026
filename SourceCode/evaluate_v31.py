"""Paired evaluation of removing the previous stock ranking. Validation is a separate step."""

import argparse
import json
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v25 as ev
import evaluate_v29 as case
import legacy_v31 as model
import market_export as export
import numpy as np
import pandas as pd
import stock_v12 as stock
from threadpoolctl import threadpool_limits

OUT = model.OUT


def diagnostic(key, d, y, b, s, err, rows):
    days, ids = np.unique(d, return_inverse=True)
    mu = stock.center(b, ids)[0]
    rate = stock.center(y, ids)[0]
    known = pd.DataFrame(
        dict(date_enc=days, reference_mean=mu, rise=rate, correct=(mu > 0) == (rate > 0.5))
    )
    stamp = pd.DataFrame(rows).merge(known, on="date_enc", how="left", validate="many_to_one")
    n = np.bincount(ids)
    for k, x in s.items():
        r = stock.unit(x, ids) * stock.unit(b, ids)
        sel = stamp.model == k
        np.testing.assert_array_equal(stamp.date_enc[sel], days)
        stamp.loc[sel, "base_corr"] = np.bincount(ids, weights=r) / n
        r = stock.unit(x, ids) * stock.unit(s["V21"], ids)
        stamp.loc[sel, "V21_corr"] = np.bincount(ids, weights=r) / n
    stamp["replay_error"] = err
    return stamp


def summary(table, dist, validation):
    totals = (
        ev.summarize(table, dist, validation)
        .drop(columns=["train_pass", "passed"], errors="ignore")
        .set_index("model")
    )
    for name, g in table.groupby("model"):
        m = g[g.period.isin(ev.PRIMARY)]
        p = g[g.period.isin(ev.ALTERNATE)]
        totals.loc[name, "wins_daily"] = m.daily_wins.sum()
        totals.loc[name, "folds_daily"] = (m.daily > 0).sum()
        totals.loc[name, "frozen_aggregate"] = g.loc[g.period == "frozen", "pooled"].iloc[0]
        totals.loc[name, "frozen_daily"] = g.loc[g.period == "frozen", "daily"].iloc[0]
        totals.loc[name, "offset_daily"] = p.daily.mean()
        totals.loc[name, "within"] = m.within.mean()
        totals.loc[name, "between"] = m.cross.mean()
        if validation:
            val = g.loc[g.period == "validation"].iloc[0]
            for field in ("daily", "worst_delete", "daily_wins", "sparse12", "within", "cross"):
                totals.loc[name, "val_" + field] = val[field]
    checks = [
        "rolling",
        "daily",
        "sparse",
        "four",
        "offset",
        "offset_daily",
        "frozen_aggregate",
        "frozen_daily",
    ]
    totals["train_pass"] = (totals[checks] > 0).all(axis=1)
    if validation:
        totals["passes"] = totals.train_pass & (totals.validation > 0) & (totals.val_daily > 0)
    return totals.reset_index()


def locked():
    paths = [
        OUT / "protocol.md",
        Path(model.__file__),
        Path(case.__file__),
        Path(ev.__file__),
        Path(__file__),
    ]
    return {p.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(p) for p in paths}


def run(validation):
    freeze = locked()
    if validation:
        saved = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
        if saved != freeze:
            raise ValueError("Source changed after Train")
        train = pd.read_csv(OUT / "train.csv")
        if not train.train_pass.any():
            raise ValueError("No eligible Train method")
    model.CACHE.mkdir(exist_ok=True, parents=True)
    data = model.inputs(validation)
    tables = []
    days = []
    sims = []
    for key in ev.TRAIN_PERIODS + (ev.VALID_PERIODS if validation else []):
        d, y, base, s, err = model.generate(data, key, ev.PERIODS[key])
        rows, draws, individual = case.evaluate(y, d, key, s)
        print(
            key,
            [round(v, 7) for v in (rows[1]["pooled"], rows[1]["daily"], rows[1]["sparse12"])],
            err,
            flush=True,
        )
        tables.extend(rows)
        days.append(diagnostic(key, d, y, base, s, err, individual))
        if key in ev.PRIMARY:
            sims.append(draws)
        np.savez_compressed(model.CACHE / (key + ".npz"), date=d, label=y, legacy=base, **s)
    frame = pd.DataFrame(tables)
    daily = pd.concat(days, ignore_index=True)
    avg = summary(frame, sims, validation)
    print(avg.round(6).to_string(index=False))
    if not validation:
        dm.save_csv(avg, "train.csv", OUT)
        dm.save_json(OUT / "lock.json", freeze)
    else:
        pd.testing.assert_frame_equal(avg[train.columns], train, rtol=1e-8, atol=1e-9, check_exact=False)
    by_direction = []
    blocks = {"primary": ev.PRIMARY, "shifted": ev.ALTERNATE, "frozen": ["frozen"]}
    if validation:
        blocks["validation"] = ["validation"]
    for k, periods in blocks.items():
        for (m, c), q in daily.loc[daily.period.isin(periods)].groupby(["model", "correct"]):
            by_direction.append(
                dict(
                    block=k,
                    model=m,
                    correct=bool(c),
                    n_days=len(q),
                    gain=q.change.mean(),
                    wins=(q.change > 1e-12).sum(),
                    auc=q.auc.mean(),
                    base_corr=q.base_corr.mean(),
                    V21_corr=q.V21_corr.mean(),
                )
            )
    for name, df in [
        ("summary", avg),
        ("folds", frame),
        ("days", daily),
        ("direction", pd.DataFrame(by_direction)),
    ]:
        dm.save_csv(df, name + ".csv", OUT)
    dm.save_json(
        model.RECORD,
        dict(
            reference="V21",
            primary=model.MAIN,
            validation=validation,
            train_eligible=avg.model[avg.train_pass].tolist(),
            sha256=freeze,
            final_fit=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args().validation)
