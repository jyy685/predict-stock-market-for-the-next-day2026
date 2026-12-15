"""Post-selection stress checks for the two price-based specialists."""

import argparse

import dispersion_v12 as dm
import features_v14 as ft
import market_evaluation as ev
import model_v14 as m
import numpy as np
import pandas as pd
import public_v12 as public
import stock_v12 as st
import width_v13 as width
from threadpoolctl import threadpool_limits

BASE = "V12"
ORIGINAL = ["flow", "nongraph"]
AUXILIARY = {
    "basic": ft.FRESH,
    "basic_shape": ft.FRESH + ft.SHAPE,
    "basic_order": ft.FRESH + ft.SHAPE + ft.ORDER,
    "basic_level": ft.FRESH + ft.SHAPE + ft.ORDER + ft.LEVEL,
    "no_level": ft.FRESH + ft.SHAPE + ft.ORDER + ft.FLOW,
    "shape_flow": ft.FRESH + ft.SHAPE + ft.FLOW,
}
EXTRA = ft.SHAPE + ft.ORDER + ft.LEVEL + ft.FLOW


def permute_rows(panel, seed):
    # Permute joint vectors in bins. The label never enters the matching variables.
    keys = panel.date_enc.to_numpy(dtype=np.int64)
    for label, size in zip(("v_change_rank", "v_turn", "v_size"), (8, 4, 4)):
        keys = keys * size + (panel[label].to_numpy() * size).astype(int).clip(0, size - 1)
    rng = np.random.default_rng(seed)
    order = np.argsort(keys, kind="stable")
    other = np.lexsort((rng.random(len(panel)), keys))
    row = np.empty(len(panel), int)
    row[order] = other
    np.testing.assert_array_equal(keys, keys[row])
    out = panel.copy()
    out[EXTRA] = panel.iloc[row][EXTRA].to_numpy()
    return out, float((row != np.arange(len(row))).mean())


def diagnostics():
    panel, _ = m.panels()
    shuffled, fraction = permute_rows(panel, dm.SEED)
    print("fraction shuffled", fraction, flush=True)
    history = dm.table(True)
    folds = []
    perday = []
    for key, (k, a, b) in dm.BLOCKS.items():
        base, v12, dates, y = m.get_reference(panel, history, key, k, a, b)
        ids = dates - a
        with np.load(m.CACHE / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["V12"], v12)
            vals = {BASE: v12, **{name: f[name] for name in ORIGINAL}}
        for name in [*AUXILIARY, "matched_shuffle", "trees40", "trees96"]:
            source = shuffled if name == "matched_shuffle" else panel
            train = source[source.date_enc <= k - 2]
            obs = source[source.date_enc.between(a, b)].drop(columns="label")
            params = st.SETTINGS.copy()
            if name.startswith("trees"):
                params["n_estimators"] = int(name[5:])
            cols = AUXILIARY.get(name, m.BANDS["nongraph"])
            vals[name] = m.mixed(base, m.experts(train, obs, k, cols, params), ids)
        folds.extend(m.evaluate(vals, dates, y, key))
        byday = dict(
            period=key,
            date_enc=np.arange(a, b + 1),
            market=st.center(base, ids)[0],
            rate=np.bincount(ids, weights=y) / np.bincount(ids),
        )
        for name, v in vals.items():
            byday[name] = ev.block_metrics(y, dates, v)[4]
        perday.append(pd.DataFrame(byday))
        print(key, "complete", flush=True)
    daily = pd.concat(perday, ignore_index=True)
    records = []
    for subset, mask in (
        ("rolling", daily.period.isin(["100", "150", "200"])),
        ("validation", daily.period == "validation"),
        ("frozen", daily.period == "frozen"),
    ):
        for model in ORIGINAL:
            for reference in [
                BASE,
                "basic",
                "basic_shape",
                "basic_order",
                "basic_level",
                "matched_shuffle",
            ]:
                gain = daily.loc[mask, model] - daily.loc[mask, reference]
                records.append(
                    dict(
                        period=subset,
                        model=model,
                        reference=reference,
                        days=len(gain),
                        daily=gain.mean(),
                        median=gain.median(),
                        wins=int((gain > 0).sum()),
                        worst=gain.min(),
                        worst_date=int(daily.loc[gain.idxmin(), "date_enc"]),
                        best=gain.max(),
                        bottom10=gain[gain <= gain.quantile(0.1)].mean(),
                        matched_shuffle_fraction=fraction,
                    )
                )
    f = pd.DataFrame(folds)
    summary = m.combine(f)
    for name, data, index in (
        ("risk", pd.DataFrame(records), False),
        ("daily_risk", daily, False),
        ("stress", f, False),
        ("stress_summary", summary, True),
    ):
        dm.save_csv(data, name + ".csv", m.OUT, index=index)
    print(summary.round(6).to_string())


def sample_dates(rng, days, n, reps, public_n):
    compressed = days - 11 * (n - 1)
    draw = np.argpartition(rng.random((reps, compressed)), n - 1, axis=1)[:, :n]
    dates = np.sort(draw, axis=1) + 11 * np.arange(n)
    assert np.diff(dates, axis=1).min() >= 12 and dates.max() < days
    order = np.argsort(rng.random(dates.shape), axis=1)
    public_dates = np.take_along_axis(dates, order[:, :public_n], axis=1)
    private = np.take_along_axis(dates, order[:, public_n:], axis=1)
    return dates, public_dates, private


def sparse_runs(reps=5000, rows=512):
    panel, _ = m.panels()
    frame = panel.loc[panel.date_enc.between(50, 274)]
    with np.load("outputs/v12/early.npz") as f:
        dates, y, base, u, v = [f[k] for k in ("date", "label", st.BASE, "expert_up", "expert_down")]
    np.testing.assert_array_equal(frame.date_enc, dates)
    np.testing.assert_array_equal(frame.label, y)
    idx = dates - 50
    s = width.robustness.market_mix(base, u, v, idx)
    fitted = {BASE: s}
    for name in ORIGINAL:
        pred = m.experts(panel[panel.date_enc <= 48], frame.drop(columns="label"), 50, m.BANDS[name])
        fitted[name] = m.mixed(base, pred, idx)
    np.savez_compressed(m.CACHE / "early.npz", date=dates, label=y, **fitted)
    rng = np.random.default_rng(dm.SEED + 321)
    results = []
    for label, n_days, n in [("train16", 200, 16), ("historical18", 225, 18)]:
        mask = idx < n_days
        obs = frame.loc[mask]
        scores = {k: v[mask] for k, v in fitted.items()}
        dates, public_ix, private = sample_dates(rng, n_days, n, reps, 5)
        parts = public.parts_by_day(obs, scores, dates, public_ix, private)
        rowparts = public.parts_by_row(obs, scores, dates[:rows], parts)
        for kind, samples in (("by_day", parts), ("by_row", rowparts)):
            for name in ORIGINAL:
                gain = samples[name] - samples[BASE]
                for j, split in enumerate(("all", "public", "private")):
                    v = gain[:, j]
                    lo, med, hi = np.quantile(v, [0.05, 0.50, 0.95])
                    results.append(
                        dict(
                            scope=label,
                            kind=kind,
                            model=name,
                            split=split,
                            reps=len(v),
                            mean=v.mean(),
                            median=med,
                            low=lo,
                            high=hi,
                            win=(v > 0).mean(),
                            disagree=(np.sign(gain[:, 1]) != np.sign(gain[:, 2])).mean(),
                        )
                    )
    out = pd.DataFrame(results)
    dm.save_csv(out, "sparse_risk.csv", m.OUT)
    print(out[out.model == "nongraph"].round(6).to_string(index=False))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--sparse", action="store_true")
    with threadpool_limits(limits=2):
        if args.parse_args().sparse:
            sparse_runs()
        else:
            diagnostics()
