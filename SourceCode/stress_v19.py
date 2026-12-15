"""Historical audit before deciding whether to release the V19 candidate."""

import dispersion_v12 as dm
import grid_v19 as grid
import market_evaluation as ev
import model_v14 as price
import model_v19 as v
import numpy as np
import pandas as pd
import public_v12 as public
import stock_v12 as st
import stress_v14 as audit
from threadpoolctl import threadpool_limits

CHOICE = "both"
EXTRA = grid.TICK + grid.FLOW
COLS = price.BANDS["nongraph"] + EXTRA


def fit(panel, k, a, b, base, ntrees=64):
    past = panel[panel.date_enc <= k - 2]
    obs = panel.loc[panel.date_enc.between(a, b)].drop(columns="label")
    params = {**st.SETTINGS, "n_estimators": ntrees}
    expert = price.experts(past, obs, k, COLS, params)
    return price.mixed(base, expert, obs.date_enc.to_numpy() - a)


def permutation(panel):
    code = panel.date_enc.to_numpy(np.int64)
    for col, n in (("v_change_rank", 8), ("v_size", 4), ("v_turn", 4)):
        code = code * n + np.floor(panel[col].to_numpy() * n).astype(int).clip(0, n - 1)
    rng = np.random.default_rng(dm.SEED)
    swap = np.empty(len(code), int)
    swap[np.argsort(code, kind="stable")] = np.lexsort((rng.random(len(code)), code))
    np.testing.assert_array_equal(code, code[swap])
    p = panel.copy()
    p[EXTRA] = p.iloc[swap][EXTRA].to_numpy()
    return p


def sparse(panel):
    obs = panel.loc[panel.date_enc.between(50, 274), ["date_enc", "sample_id", "label"]].reset_index(
        drop=True
    )
    base = st.reference(obs, 50)[0]
    with np.load(price.CACHE / "early.npz") as f:
        np.testing.assert_array_equal(f["date"], obs.date_enc)
        np.testing.assert_array_equal(f["label"], obs.label)
        scores = {"V12": f["V12"], "V14": f["nongraph"], CHOICE: fit(panel, 50, 50, 274, base)}
    np.savez_compressed(grid.CACHE / "early.npz", date=obs.date_enc, label=obs.label, **scores)
    rng = np.random.default_rng(dm.SEED + 321)
    rows = []
    for scope, m, n in [("train16", 200, 16), ("historical18", 225, 18)]:
        visible = obs.date_enc.to_numpy() < 50 + m
        block = obs[visible]
        s = {k: z[visible] for k, z in scores.items()}
        days, part, other = audit.sample_dates(rng, m, n, 5000, 5)
        full = public.parts_by_day(block, s, days, part, other)
        byrow = public.parts_by_row(block, s, days[:512], full)
        for kind, res in (("day", full), ("row", byrow)):
            for key in ("V12", "V14"):
                diff = res[CHOICE] - res[key]
                for j, tag in enumerate(("all", "public", "private")):
                    draw = diff[:, j]
                    a, mid, b = np.quantile(draw, [0.05, 0.50, 0.95])
                    rows.append(
                        dict(
                            scope=scope,
                            split=tag,
                            unit=kind,
                            reference=key,
                            n=len(draw),
                            mean=draw.mean(),
                            low=a,
                            median=mid,
                            high=b,
                            win=(draw > 0).mean(),
                            disagree=(diff[:, 1] * diff[:, 2] < 0).mean(),
                        )
                    )
    result = pd.DataFrame(rows)
    dm.save_csv(result, "sparse.csv", grid.OUT)
    print(result[result.reference == "V12"].round(6).to_string(index=False))


def detail(panel):
    day = dm.table(True)
    perm = permutation(panel)
    blocks = []
    daily = []
    stats = []
    draws = {"V12": [], "V14": []}
    for key, (k, a, b) in dm.BLOCKS.items():
        base, ref, dates, y = price.get_reference(panel, day, key, k, a, b)
        with np.load(grid.CACHE / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["V12"], ref)
            scores = {name: f[name] for name in ("V12", "V14", "both")}
        scores["shuffle"] = fit(perm, k, a, b, base)
        scores["trees96"] = fit(panel, k, a, b, base, 96)
        blocks.extend(price.evaluate(scores, dates, y, key))
        ids = dates - a
        n = np.bincount(ids)
        rate = np.bincount(ids, weights=y) / n
        level = st.center(base, ids)[0]
        daily_info = dict(
            period=key,
            date_enc=np.arange(a, b + 1),
            rate=rate,
            market=level,
            agrees=(rate > 0.5) == (level > 0),
        )
        mats = {}
        for name, s in scores.items():
            _, wins, pairs, _, auc = ev.block_metrics(y, dates, s)
            daily_info[name] = auc
            mats[name] = wins
        daily.append(pd.DataFrame(daily_info))
        counts = dm.bootstrap_counts(b - a + 1, dm.SEED + k)
        for reference in ["V12", "V14"]:
            diff = mats[CHOICE] - mats[reference]
            self_component = np.trace(diff) / pairs.sum()
            total = diff.sum() / pairs.sum()
            stats.append(
                dict(
                    period=key,
                    reference=reference,
                    n=len(rate),
                    total=total,
                    same=self_component,
                    cross=total - self_component,
                )
            )
            if key in ["100", "150", "200"]:
                pooled = ev.quadratic(counts, diff) / ev.quadratic(counts, pairs)
                day_gain = counts @ (daily_info[CHOICE] - daily_info[reference]) / len(rate)
                draws[reference].append(np.column_stack([pooled, day_gain]))
        print(key, "diagnostics done", flush=True)
    table = pd.concat(daily, ignore_index=True)
    risk = []
    for label, scope in [("rolling", ["100", "150", "200"]), ("validation", ["validation"])]:
        g = table[table.period.isin(scope)]
        for sub, mask in [("all", np.ones(len(g), bool)), ("agrees", g.agrees), ("opposed", ~g.agrees)]:
            for base in ["V12", "V14", "shuffle"]:
                delta = g.loc[mask, CHOICE] - g.loc[mask, base]
                risk.append(
                    dict(
                        section=label,
                        group=sub,
                        reference=base,
                        n=len(delta),
                        win=(delta > 0).sum(),
                        mean=delta.mean(),
                        median=delta.median(),
                        worst=delta.min(),
                        best=delta.max(),
                        worst_date=int(g.loc[delta.idxmin(), "date_enc"]),
                    )
                )
    ci = []
    for ref, collection in draws.items():
        for label, draw in zip(("pooled", "daily"), np.mean(collection, axis=0).T):
            lo, mid, hi = np.quantile(draw, [0.025, 0.5, 0.975])
            ci.append(
                dict(reference=ref, metric=label, lo=lo, median=mid, hi=hi, positive=(draw > 0).mean())
            )
    summary = price.combine(pd.DataFrame(blocks))
    for name, data in [
        ("daily", table),
        ("risk", pd.DataFrame(risk)),
        ("stress", pd.DataFrame(blocks)),
        ("stress_summary", summary.reset_index()),
        ("pairs", pd.DataFrame(stats)),
        ("uncertainty", pd.DataFrame(ci)),
    ]:
        dm.save_csv(data, name + ".csv", grid.OUT)
    print(summary.round(6).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        panel, _ = v.panels()
        detail(panel)
        sparse(panel)
