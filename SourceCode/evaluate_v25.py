"""Compare market offsets by actual AUC, holding stock ranks fixed."""

import argparse
import json
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v12 as v12
import liquidity_v25 as liq
import market_evaluation as ev
import market_export as export
import numpy as np
import pandas as pd
import tilt_v21 as prior
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

REFERENCE = "V21"
PRIMARY = ["100", "150", "200"]
ALTERNATE = ["offset_75", "offset_125", "offset_175"]
TRAIN_PERIODS = [*PRIMARY, "frozen", *ALTERNATE]
VALID_PERIODS = ["validation", "offset_225"]
PERIODS = {**dm.BLOCKS, **prior.OFFSETS}
OUT = liq.OUT


def archive(key):
    _, a, b = PERIODS[key]
    with np.load(prior.CACHE / (key + ".npz")) as f:
        dates, y, base = [f[k] for k in ("date", "label", REFERENCE)]
    np.testing.assert_array_equal(np.unique(dates), np.arange(a, b + 1))
    if np.any(np.diff(dates) < 0):
        raise ValueError("Date index out of order")
    return dates, y, base


def paired(scores, dates, y, name, consistent=None):
    dates, idx, n = np.unique(dates, return_inverse=True, return_counts=True)
    count = len(dates)
    if next(iter(scores)) != REFERENCE:
        raise ValueError("Must include the reference first")
    delta_dates = np.abs(np.subtract.outer(dates, dates))
    distant = delta_dates >= 12
    other = distant & (delta_dates % 12 != 0)
    first = distant & (delta_dates % 12 == 0)
    pos = np.bincount(idx, weights=y)
    den = np.outer(pos, n - pos)
    edges = np.r_[0, n.cumsum()]
    masks = v12.sparse_four() if count == 50 else None
    weights = dm.bootstrap_counts(count, dm.SEED + int(dates.min()) + count)
    loo = 1.0 - np.eye(count)
    records = []
    pieces = []
    draws = {}
    for key, s in scores.items():
        s = np.asarray(s, float)
        if s.shape == (count,):
            # Uniform daily scores imply ties within each day.
            d = np.subtract.outer(s, s)
            wins = den * ((d > 0) + 0.5 * (d == 0))
            level = s
            sv = s[idx]
        else:
            if len(s) != len(y) or not np.isfinite(s).all():
                raise ValueError("Shape or finite check failed")
            wins = ev.compare_matrix(y, s, edges)
            level = np.add.reduceat(s, edges[:-1]) / n
            sv = s
        if key == REFERENCE:
            old = wins
            base_level = level
        diff = wins - old
        np.testing.assert_allclose(wins.sum() / den.sum(), roc_auc_score(y, sv), atol=1e-11)
        phase = []
        for offset in range(12):
            cols = (dates - dates[0]) % 12 == offset
            phase.append(diff[np.ix_(cols, cols)].sum() / den[np.ix_(cols, cols)].sum())
        drops = ev.quadratic(loo, diff) / ev.quadratic(loo, den)
        draws[key] = ev.quadratic(weights, diff) / ev.quadratic(weights, den)
        item = dict(
            period=name,
            model=key,
            auc=wins.sum() / den.sum(),
            pooled=diff.sum() / den.sum(),
            daily=(diff.diagonal() / den.diagonal()).mean(),
            sparse12=np.mean(phase),
            distant=diff[distant].sum() / den[distant].sum(),
            other=diff[other].sum() / den[other].sum(),
            multiples=diff[first].sum() / den[first].sum(),
            lo=np.quantile(draws[key], 0.025),
            hi=np.quantile(draws[key], 0.975),
            worst_delete=drops.min(),
            best_delete=drops.max(),
            moved_pairs=int(
                (np.triu((level[:, None] - level) * (base_level[:, None] - base_level) < 0, 1)).sum()
            ),
        )
        if masks is not None:
            move = ev.quadratic(masks, diff) / ev.quadratic(masks, den)
            item.update(four=move.mean(), win4=(move > 1e-12).mean())
        records.append(item)
        if consistent is not None:
            nclean = consistent[:, None].astype(int) + consistent.astype(int)
            for v in range(3):
                choose = nclean == v
                if not choose.any():
                    continue
                pieces.append(
                    dict(
                        period=name,
                        model=key,
                        consistent_days=v,
                        weight=den[choose].sum() / den.sum(),
                        contribution=diff[choose].sum() / den.sum(),
                        auc=wins[choose].sum() / den[choose].sum(),
                    )
                )
        if key not in {REFERENCE} and not key.startswith("only_"):
            np.testing.assert_allclose(diff.diagonal(), 0, atol=0.5)
    return records, pieces, draws


def summarize(table, sim, include_val):
    rows = []
    for name, g in table.groupby("model"):
        a = g[g.period.isin(PRIMARY)]
        p = g[g.period.isin(ALTERNATE)]
        fixed = g[g.period == "frozen"].iloc[0]
        row = dict(
            model=name,
            rolling=a.pooled.mean(),
            sparse=a.sparse12.mean(),
            distant=a.distant.mean(),
            other=a.other.mean(),
            four=a.four.mean(),
            frozen=fixed.sparse12,
            offset=p.pooled.mean(),
            offset_sparse=p.sparse12.mean(),
            offset_distant=p.distant.mean(),
            wins=(a.pooled > 0).sum(),
            sparse_wins=(a.sparse12 > 0).sum(),
            daily=a.daily.mean(),
            min_loo=a.worst_delete.min(),
        )
        z = np.mean([f[name] for f in sim], axis=0)
        row["lo"], row["hi"] = np.quantile(z, [0.025, 0.975])
        row["train_pass"] = bool(
            min(
                row[c]
                for c in [
                    "rolling",
                    "sparse",
                    "distant",
                    "four",
                    "frozen",
                    "offset",
                    "offset_sparse",
                    "offset_distant",
                ]
            )
            > 0
            and min(row["wins"], row["sparse_wins"]) >= 2
        )
        if include_val:
            val = g[g.period == "validation"].iloc[0]
            late = g[g.period == "offset_225"].iloc[0]
            row.update(
                validation=val.pooled,
                val_distant=val.distant,
                late=late.pooled,
                passed=bool(row["train_pass"] and val.pooled > 0),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main(validation):
    data, audit = liq.data(validation)
    results = []
    pieces = []
    draws = []
    for key in TRAIN_PERIODS + (VALID_PERIODS if validation else []):
        origin, a, b = PERIODS[key]
        d, y, base = archive(key)
        idx = d - a
        np.testing.assert_allclose(
            np.bincount(idx, weights=y) / np.bincount(idx), audit.rate.loc[a:b], atol=1e-11
        )
        change, fresh = liq.predict(data.loc[: origin - 2], data.loc[a:b])
        preds = {REFERENCE: base, **{name: base + w[idx] for name, w in change.items()}, **fresh}
        stats, parts, unc = paired(preds, d, y, key, audit.consistent.loc[a:b].to_numpy())
        results.extend(stats)
        pieces.extend(parts)
        if key in PRIMARY:
            draws.append(unc)
    full = pd.DataFrame(results)
    avg = summarize(full, draws, validation)
    s = avg.set_index("model")
    print(s.round(6).to_string())
    sources = [liq.OUT / "protocol.md", Path(liq.__file__), Path(__file__)]
    freeze = {f.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(f) for f in sources}
    if not validation:
        dm.save_csv(avg, "train.csv", OUT)
        dm.save_json(OUT / "lock.json", freeze)
    else:
        if freeze != json.loads((OUT / "lock.json").read_text(encoding="utf-8")):
            raise ValueError("Method changed after Train audit")
        trained = pd.read_csv(OUT / "train.csv")
        pd.testing.assert_frame_equal(
            avg[trained.columns], trained, check_exact=False, rtol=1e-8, atol=1e-9
        )
        dm.save_csv(full, "folds.csv", OUT)
        dm.save_csv(pd.DataFrame(pieces), "decomposition.csv", OUT)
        dm.save_csv(audit, "audit.csv", OUT, index=True)
        dm.save_csv(avg, "summary.csv", OUT)
        dm.save_json(
            liq.RECORD,
            dict(
                reference=REFERENCE,
                sha256=freeze,
                model_list=s.index.tolist(),
                final_fit=False,
                dates=PERIODS,
                selection=s.index[s.passed].tolist(),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().validation)
