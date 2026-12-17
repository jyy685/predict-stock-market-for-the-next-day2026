"""Evaluate the V35 strength rule versus a constant and time-shift controls."""

import argparse
import json
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v25 as ev
import evaluate_v29 as case
import evaluate_v31 as base
import market_export as export
import numpy as np
import pandas as pd
import strength_v35 as s
from threadpoolctl import threadpool_limits


def qualify(frame):
    t = frame.set_index("model")
    v = t.loc["limit"]
    matches = t.loc[["shift1", "shift2", "shift3"], ["daily", "rolling"]].mean()
    return bool(
        v.train_pass and v.wins >= 2 and v.daily > matches.daily and v["rolling"] > matches["rolling"]
    )


def run(validation):
    files = [
        s.OUT / "protocol.md",
        Path(s.__file__),
        Path(__file__),
        Path(base.__file__),
        Path(case.__file__),
    ]
    config = {f.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(f) for f in files}
    if validation:
        train = pd.read_csv(s.OUT / "train.csv")
        if not qualify(train) or config != json.loads((s.OUT / "lock.json").read_text(encoding="utf-8")):
            raise ValueError("No qualifying frozen rule")
    s.CACHE.mkdir(exist_ok=True, parents=True)
    _, raw, day = s.old.inputs(validation)
    metrics = []
    sims = []
    details = []
    for key in ev.TRAIN_PERIODS + (ev.VALID_PERIODS if validation else []):
        d, y, legacy, sc, err = s.panel(raw, day, key, ev.PERIODS[key])
        rows, draws, daily = case.evaluate(y, d, key, sc)
        metrics.extend(rows)
        if key in ev.PRIMARY:
            sims.append(draws)
        info = base.diagnostic(key, d, y, legacy, sc, err, daily)
        info = info[info.model == "limit"].copy()
        info["weight"] = s.candidate(info.reference_mean)
        details.append(info)
        np.savez_compressed(s.CACHE / (key + ".npz"), date=d, label=y, V21=sc["V21"], limit=sc["limit"])
        print(key, rows[1]["pooled"], rows[1]["daily"], flush=True)
    frame = pd.DataFrame(metrics)
    avg = base.summary(frame, sims, validation)
    chosen = qualify(avg)
    if not validation:
        dm.save_json(s.OUT / "lock.json", config)
        dm.save_csv(avg, "train.csv", s.OUT)
    else:
        pd.testing.assert_frame_equal(avg[train.columns], train, rtol=1e-8, atol=1e-9, check_exact=False)
    df = pd.concat(details, ignore_index=True)
    df["window"] = df.period.where(~df.period.isin(ev.PRIMARY), "rolling")
    df.loc[df.period.isin(ev.ALTERNATE), "window"] = "shifted"
    groups = (
        df.groupby(["window", "correct"])
        .change.agg(days="size", mean="mean", wins=lambda z: (z > 0).sum())
        .reset_index()
    )
    for name, table in [("summary", avg), ("folds", frame), ("days", df), ("direction", groups)]:
        dm.save_csv(table, name + ".csv", s.OUT)
    dm.save_json(
        s.LOG,
        dict(
            reference="V21",
            primary="limit",
            hashes=config,
            train_qualified=chosen,
            validation=validation,
            final_fit=False,
        ),
    )
    print(avg.round(6).to_string(index=False))
    print("Qualified", chosen)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        run(arg.parse_args().validation)
