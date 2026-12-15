"""Paired incremental test of the fixed V15 movement network on V19."""

from pathlib import Path

import dispersion_v12 as dm
import factors_v15 as graph
import grid_v19 as grid
import market_export as export
import model_v14 as price
import numpy as np
import pandas as pd
import public_v12 as public
import stress_v14 as stress
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

OUT = Path("Results/V21")
CACHE = Path("outputs/v21")
RECORD = Path("experiments/tilt_v21.json")
TRAIN = ["date_enc", "Stk_enc", "feature013"]
OBS = ["date_enc", "Stk_enc", *[f"up_lag{k}" for k in range(5)]]
FIELDS = list(dict.fromkeys([*TRAIN, *OBS, "feature012", "sample_id"]))
OFFSETS = {f"offset_{k}": (k, k, k + 49) for k in (75, 125, 175, 225)}


def build_fit(train, daily):
    if {"label", "rate", "positives"}.intersection(train) or {"label", "rate", "positives"}.intersection(
        daily
    ):
        raise ValueError("Fit accepts no outcomes")
    return graph.fit_tilt(train[TRAIN], daily.persistence)


def apply(fit, obs, daily, base):
    if {"label", "rate", "positives"}.intersection(obs) or {"label", "rate", "positives"}.intersection(
        daily
    ):
        raise ValueError("No outcomes accepted")
    s = graph.apply_tilt(fit, obs[OBS], daily.persistence, base)
    ids = np.unique(obs.date_enc, return_inverse=True)[1]
    for old, new in zip(price.stock.center(base, ids)[::2], price.stock.center(s, ids)[::2]):
        np.testing.assert_allclose(old, new, atol=1e-9, rtol=0)
    return s


def historical():
    blocks = []
    days = []
    data = (
        pd.concat(
            [pd.read_parquet(f"{s}.parquet", columns=FIELDS + ["label"]) for s in ("Train", "Validation")],
            ignore_index=True,
        )
        .sort_values(["date_enc", "Stk_enc"])
        .reset_index(drop=True)
    )
    y = data.pop("label").to_numpy()
    node = price.stock.rows(274)
    np.testing.assert_array_equal(data.sample_id, node.sample_id)
    np.testing.assert_array_equal(node.label, y)
    daily = dm.table(True)[["persistence"]]
    for key, (k, a, b) in {**dm.BLOCKS, **OFFSETS, "early": (50, 50, 274)}.items():
        past = data[data.date_enc <= k - 2]
        obs = data[data.date_enc.between(a, b)]
        truth = y[obs.index]
        future = daily.loc[a:b]
        fit = build_fit(past, daily.loc[: k - 2])
        with np.load(grid.CACHE / f"{key}.npz") as f:
            np.testing.assert_array_equal(f["date" if key == "early" else "dates"], obs.date_enc)
            np.testing.assert_array_equal(f["label"], truth)
            s12 = f["V12"]
            base = f["both"]
        proposed = apply(fit, obs, future, base)
        scores = {"V12": s12, "V19": base, "V21": proposed, "V15": apply(fit, obs, future, s12)}
        if key in dm.BLOCKS:
            groups = (
                past.assign(rank=past.groupby("date_enc").feature012.rank(pct=True))
                .groupby("Stk_enc")["rank"]
                .mean()
            )
            groups = pd.qcut(groups.reindex(fit[1]), 5, labels=False).to_numpy()
            rng = np.random.default_rng(dm.SEED + k)
            for i in range(4):
                ix = np.arange(len(groups))
                for j in range(5):
                    sel = groups == j
                    ix[sel] = rng.permutation(ix[sel])
                shifted = (fit[0], fit[1], fit[2][ix], fit[3])
                scores["null" + str(i)] = apply(shifted, obs, future, base)
        np.savez_compressed(CACHE / f"{key}.npz", date=obs.date_enc, label=truth, **scores)
        if key == "early":
            schedule = stress.sample_dates(np.random.default_rng(dm.SEED + 650), 225, 18, 5000, 5)
            frame = obs[["date_enc"]].assign(label=truth)
            p = public.parts_by_day(frame, scores, *schedule)
            rows = []
            for ref in ["V12", "V19"]:
                for j, name in enumerate(["all", "public", "private"]):
                    gain = p["V21"][:, j] - p[ref][:, j]
                    rows.append(
                        dict(
                            reference=ref,
                            scope=name,
                            mean=gain.mean(),
                            wins=(gain > 0).mean(),
                            lo=np.quantile(gain, 0.05),
                            hi=np.quantile(gain, 0.95),
                        )
                    )
            dm.save_csv(pd.DataFrame(rows), "sparse.csv", OUT)
            continue
        for reference in ["V12", "V19"]:
            inputs = {
                "V12": scores[reference],
                **{name: s for name, s in scores.items() if name not in [reference, "V12"]},
            }
            for row in price.evaluate(inputs, obs.date_enc.to_numpy(), truth, key):
                row["reference"] = reference
                if row["model"] == "V12":
                    row["model"] = reference
                blocks.append(row)
        for d, g in obs.assign(y=truth, base=base, proposed=proposed).groupby("date_enc"):
            days.append(
                dict(
                    period=key,
                    date_enc=d,
                    old=roc_auc_score(g.y, g.base),
                    new=roc_auc_score(g.y, g.proposed),
                )
            )
        print(key, "computed", flush=True)
    results = pd.DataFrame(blocks)
    dm.save_csv(results, "folds.csv", OUT)
    dm.save_csv(pd.DataFrame(days), "daily.csv", OUT)
    totals = []
    for name, g in results.groupby("reference"):
        primary = price.combine(g)
        offset = (
            g[g.period.str.startswith("offset")].groupby("model")[["pooled", "daily", "sparse12"]].mean()
        )
        totals.append(primary.join(offset.add_prefix("offset_")).assign(reference=name).reset_index())
    summary = pd.concat(totals, ignore_index=True)
    dm.save_csv(summary, "summary.csv", OUT)
    dm.save_json(
        RECORD,
        dict(
            protocol=export.sha256(OUT / "protocol.md"),
            uses_test=False,
            train_max=248,
            parents=["V15", "V19"],
            checks=summary[summary.model == "V21"][["reference", "checks"]].to_dict("records"),
        ),
    )
    print(summary[summary.reference == "V19"].round(6).to_string(index=False))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=2):
        historical()
