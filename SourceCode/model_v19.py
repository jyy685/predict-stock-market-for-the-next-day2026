"""Test the incremental value of tick and activity variables relative to V14."""

import argparse
from pathlib import Path

import dispersion_v12 as dm
import grid_v19 as grid
import market_export as export
import model_v14 as price
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

RECORD = Path("experiments/grid_v19.json")
CHOICES = {"tick": grid.TICK, "grid": grid.FLOW, "both": grid.TICK + grid.FLOW}


def panels():
    panel, old = price.panels()
    x = pd.concat(
        [pd.read_parquet(grid.CACHE / (s + "_node.parquet")) for s in ("Train", "Validation")],
        ignore_index=True,
    )
    z = pd.concat([pd.read_parquet(grid.CACHE / (s + "_daily.parquet")) for s in ("Train", "Validation")])
    for key in ("sample_id", "date_enc"):
        np.testing.assert_array_equal(x[key], panel[key])
    np.testing.assert_array_equal(old.index, z.index)
    merged = pd.concat([panel, x[grid.TICK + grid.FLOW]], axis=1)
    return merged, z


def market(past, obs, k, daily, base):
    price.guard(past, obs, k)
    if set(daily) & {"rate", "label", "positives"}:
        raise ValueError("Outcomes not accepted")
    rate = past.groupby("date_enc").label.mean()
    forecast = obs.date_enc.unique()
    idx = np.searchsorted(forecast, obs.date_enc.to_numpy())
    names = {
        **grid.MARKET,
        "activity": grid.MARKET["turn"] + grid.MARKET["liquidity"],
        "all": [key for cols in grid.MARKET.values() for key in cols],
    }
    result = {}
    for name, cols in names.items():
        train = daily.loc[rate.index, cols]
        future = daily.loc[forecast, cols]

        def project(data, train=train, cols=cols):
            return np.column_stack([dm.empirical(data[col], train[col], midpoint=True) for col in cols])

        reg = Ridge(alpha=100).fit(project(train), rate)
        score = reg.predict(project(future))
        result["adjust_" + name] = base + 2 * (score - rate.mean())[idx]
        if name == "all":
            result["raw_market"] = score[idx]
    return result


def calculate(panel, z, day, name, origin, a, b):
    train = panel[panel.date_enc <= origin - 2]
    obs = panel[panel.date_enc.between(a, b)].drop(columns="label")
    base, s, d, y = price.get_reference(panel, day, name, origin, a, b)
    with np.load(price.CACHE / (name + ".npz")) as cache:
        np.testing.assert_array_equal(cache["dates"], d)
        np.testing.assert_array_equal(cache["label"], y)
        np.testing.assert_array_equal(cache["V12"], s)
        ref = cache["nongraph"]
    result = {"V12": s, "V14": ref}
    result.update(market(train, obs, origin, z, ref))
    for tag, extra in CHOICES.items():
        cols = price.BANDS["nongraph"] + extra
        pred = price.experts(train, obs, origin, cols)
        result[tag] = price.mixed(base, pred, d - a)
    return result, d, y


def evaluate(offset=False):
    panel, z = panels()
    day = dm.table(True)
    windows = {f"offset_{k}": (k, k, k + 49) for k in (75, 125, 175, 225)} if offset else dm.BLOCKS
    paired = []
    for name, (k, a, b) in windows.items():
        scores, d, y = calculate(panel, z, day, name, k, a, b)
        np.savez_compressed(grid.CACHE / (name + ".npz"), dates=d, label=y, **scores)
        # Recalculate pairwise and four-date quantities directly versus each reference.
        for ref in ("V12", "V14"):
            rest = {m: v for m, v in scores.items() if m != ref}
            inputs = {
                "V12": scores[ref],
                **{("prior" if t == "V12" else t): val for t, val in rest.items()},
            }
            for row in price.evaluate(inputs, d, y, name):
                row["reference"] = ref
                row["model"] = {"V12": ref, "prior": "V12"}.get(row["model"], row["model"])
                paired.append(row)
        print(name, "done", flush=True)
    frame = pd.DataFrame(paired)
    prefix = "offset_" if offset else ""
    dm.save_csv(frame, prefix + "folds.csv", grid.OUT)
    rows = []
    for ref, g in frame.groupby("reference"):
        if not offset:
            s = price.combine(g)
            for item in s.index:
                if item.startswith("adjust_"):
                    r = s.loc[item]
                    s.loc[item, "checks"] = bool(
                        min(r[k] for k in ["pooled", "four", "sparse12", "frozen", "val"]) > 0
                        and min(r.wins, r.sparse_wins) >= 2
                    )
        else:
            s = g.groupby("model")[["pooled", "daily", "sparse12", "four", "share4"]].mean()
        rows.append(s.assign(reference=ref).reset_index())
    summary = pd.concat(rows, ignore_index=True)
    dm.save_csv(summary, prefix + "summary.csv", grid.OUT)
    if not offset:
        dm.save_json(
            RECORD,
            dict(
                protocol=export.sha256(grid.OUT / "protocol.md"),
                uses_test=False,
                reference="V14 nongraph",
                train_max=248,
                checks=summary[summary.checks][["reference", "model"]].to_dict("records"),
            ),
        )
    print(summary[summary.reference == "V14"].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", action="store_true")
    with threadpool_limits(limits=2):
        evaluate(parser.parse_args().offset)
