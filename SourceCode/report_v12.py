"""Turn verified fold predictions into interpretable V12 diagnostics and the run record."""

import itertools
import json

import dispersion_v12 as dm
import evaluate_v12 as review
import market_evaluation as ev
import market_export as export
import numpy as np
import pandas as pd
import robust_v12 as robust
import stock_v12 as stock
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE = stock.BASE
FREEZE = "616c28a607711716050805cdeb9def23efecbb225fc10d77d8ddc01ccbfabfbf"


def drift(day):
    records = []
    for k in [50, *dm.ORIGINS, 250]:
        train = day.loc[: k - 2]
        test = day.loc[k : k + 49]
        x0 = train.drop(columns=["rate", "positives"])
        x = dm.design(x0, x0)
        z = dm.design(test.drop(columns=["rate", "positives"]), x0)
        scaler = StandardScaler().fit(x[dm.SIGNALS["core"]])
        a = abs(train.rate - 0.5)
        b = abs(test.rate - 0.5)
        fit = Ridge(alpha=50).fit(np.clip(scaler.transform(x[dm.SIGNALS["core"]]), -4, 4), a)
        records.append(
            dict(
                origin=k,
                train_end=k - 2,
                days=len(test),
                mean_train=a.mean(),
                mean_eval=b.mean(),
                train_amp_rho=dm.corr(x.legacy, a),
                eval_amp_rho=dm.corr(z.legacy, b),
                eval_signed_rho=dm.corr(z.legacy, test.rate),
                fit_amp_coefficient=fit.coef_[-1],
                legacy_mean=z.legacy.mean(),
            )
        )
    return pd.DataFrame(records)


def decompose(day):
    reference = pd.read_csv(dm.OUT / "gate_folds.csv").set_index(["period", "model"])
    summary = []
    daily = []
    for name, (origin, first, last) in dm.BLOCKS.items():
        with np.load(review.LOCAL / f"experts_{origin}.npz") as f:
            pick = (f["date"] >= first) & (f["date"] <= last)
            dates, y, base, u, v = [f[k][pick] for k in ("date", "label", "base", "up", "down")]
        ids = dates - first
        new = robust.market_mix(base, u, v, ids)
        n = np.bincount(ids)
        np.testing.assert_array_equal(n, day.loc[first:last, "n"])
        np.testing.assert_array_equal(np.bincount(ids, weights=y), day.loc[first:last, "positives"])
        mu = stock.center(base, ids)[0]
        x, w0, p, _, d0 = ev.block_metrics(y, dates, base)
        z, w1, _, _, d1 = ev.block_metrics(y, dates, new)
        for m, metrics in ((BASE, x), ("market", z)):
            np.testing.assert_allclose(
                metrics["pooled"], reference.loc[(name, m), "pooled"], rtol=0, atol=1e-9
            )
        diff = w1 - w0
        total = diff.sum() / p.sum()
        within = diff.trace() / p.sum()
        np.testing.assert_allclose(total, z["pooled"] - x["pooled"], rtol=0, atol=1e-12)
        summary.append(
            dict(
                period=name,
                days=len(n),
                rows=len(y),
                pooled_delta=total,
                within_contribution=within,
                cross_contribution=total - within,
                same_day_pair_share=p.trace() / p.sum(),
                daily_wins=int((d1 > d0).sum()),
                daily_delta=(d1 - d0).mean(),
                min_delta=(d1 - d0).min(),
                median_delta=np.median(d1 - d0),
                min_old=d0.min(),
                min_new=d1.min(),
            )
        )
        stops = np.r_[0, n.cumsum()]
        for i, (a, b) in enumerate(itertools.pairwise(stops)):
            target = y[a:b]
            minority = target.mean() < 0.5
            less = target if minority else 1.0 - target
            group = target.mean() > 0.5
            # Oracle direction supplies the definition of the minority, not a prediction.
            lift0 = review.minority_stat(target, base[a:b])[1]
            lift1 = review.minority_stat(target, new[a:b])[1]
            pick = np.argsort(new[a:b] - base[a:b])
            size = int(np.ceil(len(target) * 0.1))
            moved_up = target[pick[-size:]].mean()
            moved_down = target[pick[:size]].mean()
            daily.append(
                dict(
                    period=name,
                    date_enc=i + first,
                    mean_score=mu[i],
                    p=target.mean(),
                    majority_up=group,
                    minority_share=less.mean(),
                    strong_imbalance=abs(target.mean() - 0.5) >= 0.20,
                    base_auc=d0[i],
                    market_auc=d1[i],
                    gain=d1[i] - d0[i],
                    base_lift=lift0,
                    market_lift=lift1,
                    promoted_minus_demoted=moved_up - moved_down,
                )
            )
    return pd.DataFrame(summary), pd.DataFrame(daily)


def grouped(days):
    out = []
    for period, mask in (
        ("rolling", days.period.isin(review.PRIMARY)),
        ("validation", days.period == "validation"),
    ):
        sub = days[mask]
        for regime, h in [
            ("all", sub),
            ("up", sub[sub.majority_up]),
            ("non_up", sub[~sub.majority_up]),
            ("extreme", sub[sub.strong_imbalance]),
            ("ordinary", sub[~sub.strong_imbalance]),
        ]:
            out.append(
                dict(
                    period=period,
                    regime=regime,
                    n=len(h),
                    wins=int((h.gain > 0).sum()),
                    minority=h.minority_share.mean(),
                    base_auc=h.base_auc.mean(),
                    market_auc=h.market_auc.mean(),
                    gain=h.gain.mean(),
                    base_lift=h.base_lift.mean(),
                    market_lift=h.market_lift.mean(),
                    promoted_minus_demoted=h.promoted_minus_demoted.mean(),
                )
            )
    return pd.DataFrame(out)


def record():
    day = dm.table(True)
    b1 = drift(day)
    pairwise, details = decompose(day)
    outcomes = grouped(details)
    dm.save_csv(b1, "factor_drift.csv")
    dm.save_csv(pairwise, "gain_attribution.csv")
    dm.save_csv(details, "expert_changes.csv")
    dm.save_csv(outcomes, "minority.csv")
    print(pairwise.round(6).to_string(index=False))
    print(outcomes.round(5).to_string(index=False))
    print(b1.round(5).to_string(index=False))
    freeze = dm.OUT / "pre_submission_20261215.csv"
    if export.sha256(freeze) != FREEZE:
        raise ValueError("Forecast record changed")
    metrics = pd.read_csv(dm.OUT / "gate_comparison.csv", index_col="model")
    summary = pd.read_csv(dm.OUT / "paired.csv", index_col="model")
    ledger = pd.read_csv(freeze).iloc[0]
    meta = json.loads((dm.OUT / "manifest.json").read_text(encoding="utf8"))
    actual = pd.read_csv(dm.OUT / "reported.csv").iloc[0]
    assert actual.sha256 == ledger.sha256 and actual.status == "Complete"
    np.testing.assert_allclose(actual.public_score - ledger.public_reference, actual.gain, atol=1e-10)
    if (
        export.sha256(dm.OUT / ledger.file) != ledger.sha256
        or ledger.sha256 != meta["submission"]["sha256"]
    ):
        raise ValueError("CSV does not match the submission record")
    prior = json.loads((dm.OUT / "target_checks.json").read_text(encoding="utf8"))
    assert export.sha256(dm.OUT / "protocol.md") == prior["protocol_sha256"]
    stress = pd.read_csv(dm.OUT / "gate_splits.csv").query("model=='market'")
    np.testing.assert_allclose(
        [ledger.rolling_delta, ledger.sparse12_delta, ledger.validation_delta, ledger.historical18_delta],
        [
            metrics.loc["market", "delta_pooled"],
            metrics.loc["market", "delta_sparse12"],
            metrics.loc["market", "val_delta_pooled"],
            stress.iloc[0].gain,
        ],
        rtol=0,
        atol=1e-9,
    )
    index = sorted(
        p for p in dm.OUT.iterdir() if p.suffix in (".csv", ".json") and p.name != "reported.csv"
    )
    run = dict(
        start="05a340d",
        seed=dm.SEED,
        historical_only=True,
        fit_and_audit="Fit on Train only. Historical validation was reused. No leaderboard fit.",
        decision="market",
        post_hoc=True,
        forecast_record=FREEZE,
        checks=prior,
        primary_results=summary.to_dict("index"),
        followup=metrics.to_dict("index"),
        decomposition=pairwise.to_dict("records"),
        minority=outcomes.to_dict("records"),
        drift=b1.to_dict("records"),
        stress=stress.to_dict("records"),
        candidate=meta,
        reported=actual.to_dict(),
        files={str(p.as_posix()): export.sha256(p) for p in index},
    )
    dm.save_json(dm.RECORD, run)
    return run


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        record()
