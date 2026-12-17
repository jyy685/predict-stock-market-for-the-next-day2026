"""Describe score distance and test the incremental score estimator via time-forward simulations."""

from itertools import combinations
from pathlib import Path

import dispersion_v12 as dm
import market_export as export
import numpy as np
import pair_scores_v36 as m
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits


def reported():
    old = pd.read_csv("Results/V10/scored_models.csv").set_index("version").reported
    a = old.loc[list(m.NAMES[:8])].tolist()
    a.append(pd.read_csv("Results/V11/reported.csv").set_index("version").loc["size_safe", "actual"])
    for name in ("V12", "V21"):
        f = pd.read_csv(f"Results/{name}/reported.csv")
        if len(f) != 1 or f.status.iloc[0] != "Complete":
            raise ValueError("Missing completed score")
        a.append(float(f.public_score.iloc[0]))
    return np.array(a, float)


def replication(tables, scores):
    rows = []
    for key, p in tables.items():
        for i, k in enumerate(m.NAMES):
            rows.append(
                dict(
                    window=key,
                    model=k,
                    public=scores[i],
                    auc=p.complete()[i],
                    sparse=p.phase()[i],
                    daily=(np.diag(p.wins[i]) / np.diag(p.den)).mean(),
                )
            )
    f = pd.DataFrame(rows)
    reference = pd.read_csv("Results/V11/replication.csv").set_index("model").loc[list(m.OLD)]
    rolling = f[f.window.isin(["100", "150", "200"])].groupby("model")[["auc", "sparse"]].mean()
    np.testing.assert_allclose(
        reference[["rolling", "sparse"]], rolling.loc[list(m.OLD)], atol=2e-8, rtol=0
    )
    np.testing.assert_allclose(
        reference.val_pooled,
        f[f.window == "validation"].set_index("model").auc.loc[list(m.OLD)],
        atol=2e-8,
        rtol=0,
    )
    return f


def similarity(tables, scores):
    comparisons = m.distance([tables[k] for k in ("100", "150", "200")], scores)
    rng = np.random.default_rng(m.SEED)
    perms = np.vstack([scores, *[rng.permutation(scores) for _ in range(5000)]])
    i, j = np.array(list(combinations(range(len(scores)), 2))).T
    gaps = abs(perms[:, i] - perms[:, j]).round(10)
    np.testing.assert_allclose(gaps[0], comparisons.public_gap, atol=1e-10)

    def z(x):
        ranks = rankdata(x, axis=-1)
        return (ranks - ranks.mean(axis=-1, keepdims=True)) / ranks.std(axis=-1, keepdims=True)

    result = []
    r = z(gaps)
    for stat in ["history_gap", "pair_rms", "cross_rms", "daily_rms"]:
        vals = z(comparisons[stat].to_numpy().round(10))
        rho = r @ vals / len(vals)
        result.append(
            dict(
                quantity=stat,
                spearman=rho[0],
                perm_low=np.quantile(rho[1:], 0.025),
                perm_high=np.quantile(rho[1:], 0.975),
                tail_fraction=(1 + np.sum(abs(rho[1:]) >= abs(rho[0]) - 1e-12)) / len(rho),
            )
        )
    closest = []
    for i, k in enumerate(m.NAMES):
        df = comparisons[(comparisons.a == k) | (comparisons.b == k)].copy()
        df["other"] = np.where(df.a == k, df.b, df.a)
        d = df.sort_values("public_gap").iloc[0]
        best = df.sort_values("pair_rms").iloc[0]
        closest.append(
            dict(
                model=k,
                public=scores[i],
                closest_score=d.other,
                difference=d.public_gap,
                nearest_pattern=best.other,
                matched=bool(d.other == best.other),
                pair_difference=d.pair_rms,
                minimum_difference=best.pair_rms,
            )
        )
    return comparisons, pd.DataFrame(result), pd.DataFrame(closest)


def lessons(tables):
    rows = []
    details = []
    for step, key in enumerate(["150", "200", "validation", "frozen"]):
        target = tables[key]
        sources = [
            tables[k].subset(np.arange(50) < 49)
            for k in ("100", "150", "200")
            if int(k) + 50 <= target.days[0]
        ]
        if not sources or any(s.days[-1] + 1 >= target.days[0] for s in sources):
            raise ValueError("Missing embargo")
        tests = (
            [("frozen", 8, 12)]
            if key == "frozen"
            else [("count", 18, 1), ("short", 5, 1), ("gap", 4 if len(target.days) == 50 else 2, 12)]
        )
        for i, (scenario, k, space) in enumerate(tests):
            ix = m.draw(len(target.days), k, space, 2000, m.SEED + 50 * step + i)
            truth = target.samples(ix)
            baseline = truth[:, m.BASE]
            actual = truth - baseline[:, None]
            forecasts = []
            for source in sources:
                pred, slopes = m.forecast(source, baseline, k)
                forecasts.append(pred)
                for j, name in enumerate(m.NAMES):
                    details.append(
                        dict(
                            model=name,
                            target=key,
                            scenario=scenario,
                            start=int(source.days.min()),
                            last=int(source.days.max()),
                            n=k,
                            slope=slopes[j],
                        )
                    )
            for rule in forecasts[0]:
                guess = np.mean([p[rule] for p in forecasts], axis=0)
                for j, name in enumerate(m.NAMES):
                    if j == m.BASE:
                        continue
                    delta = actual[:, j]
                    err = guess[:, j] - delta
                    called = np.abs(guess[:, j]) > 1e-12
                    direction = (
                        float(np.mean(delta[called] * guess[called, j] > 0)) if called.any() else np.nan
                    )
                    rows.append(
                        dict(
                            target=key,
                            scenario=scenario,
                            rule=rule,
                            model=name,
                            n=k,
                            draws=len(delta),
                            unique_sets=len(np.unique(ix, axis=0)),
                            mae=abs(err).mean(),
                            bias=err.mean(),
                            direction=direction,
                            called=called.mean(),
                            loss95=np.quantile(abs(err), 0.95),
                            mean_effect=delta.mean(),
                        )
                    )
    detail = pd.DataFrame(rows)
    selected = (
        detail.groupby(["scenario", "rule", "target"])[["mae", "bias", "direction", "called", "loss95"]]
        .mean()
        .reset_index()
    )
    summary = (
        selected.groupby(["scenario", "rule"])[["mae", "bias", "direction", "called", "loss95"]]
        .mean()
        .reset_index()
    )
    return detail, pd.DataFrame(details), selected, summary


def main():
    m.OUT.mkdir(parents=True, exist_ok=True)
    tables = {k: m.panel(k) for k in m.WINDOWS}
    detailed, slopes, per_period, summary = lessons(tables)
    # Real scores enter the separately reported descriptive analysis only.
    scores = reported()
    perf = replication(tables, scores)
    pairs, assoc, nearest = similarity(tables, scores)
    outputs = dict(
        replication=perf,
        pairs=pairs,
        associations=assoc,
        nearest=nearest,
        scenarios=detailed,
        slopes=slopes,
        periods=per_period,
        summary=summary,
    )
    for name, frame in outputs.items():
        dm.save_csv(frame, name + ".csv", m.OUT)
    code = [Path(m.__file__), Path(__file__), m.OUT / "protocol.md"]
    dm.save_json(
        m.RECORD,
        dict(
            generated=False,
            submission=False,
            reference=m.NAMES[m.BASE],
            names=list(m.NAMES),
            windows=m.WINDOWS,
            seed=m.SEED,
            reps=2000,
            permutations=5000,
            hashes={p.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(p) for p in code},
        ),
    )
    print(assoc.round(5).to_string(index=False))
    print(nearest.round(5).to_string(index=False))
    print(summary.pivot(index="scenario", columns="rule", values="mae").round(6).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
