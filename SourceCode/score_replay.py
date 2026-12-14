"""Outer time validation, historical score replay and immutable pre-submission snapshots."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits

import export_v10
import market_export as export
import score_matching as sm
import score_panels as sp
from score_panels import OUT, REF, OLD, NAMES, TEN, NEW

RECORD = Path("experiments/score_replay_v11.json")
WINDOWS = ((150, 199), (200, 249), (250, 274))
FIELDS = ["mae", "bias", "called", "direction", "coverage", "width", "effective_days", "fallback"]
REFERENCE_SCORE = .64340


def write(frame, name):
    frame.to_csv(OUT / (name+".csv"), index=False, float_format="%.9f", lineterminator="\n")


def train_lessons(observed, protocol="count", ref=sm.B):
    learned = []
    for start, end in WINDOWS[:2]:
        lesson, _ = sm.forward(start, end-1, protocol, observed, learned, ref)
        learned.append(lesson)
    return learned


def validation(observed):
    rows = []
    for tag in ("count", "gap"):
        lessons = train_lessons(observed, tag)
        for i, (start, end) in enumerate(WINDOWS):
            rows.extend(sm.forward(start, end, tag, observed, lessons[:i])[1])
    rows.extend(sm.forward(150, 249, "frozen", observed, [])[1])
    detail = pd.DataFrame(rows)
    if (detail.last_history + 1 >= detail.origin).any():
        raise ValueError("Leakage in validation")
    write(detail, "windows")
    by = detail.groupby(["group", "protocol", "origin", "method"])[FIELDS].mean()
    table = by.groupby(level=["group", "protocol", "method"]).mean()
    write(table.reset_index(), "validation")
    primary = table.loc["prior"].mae.unstack("method")
    block = by.loc[("prior", "count")].mae.unstack("method")
    gain = 1. - primary.at["count", "shrink"]/primary.at["count", "tie"]
    wins = int((block.shrink < block.tie).sum())
    gap_change = primary.at["gap", "shrink"] - primary.at["gap", "tie"]
    passed = bool((gain >= .05) and (wins >= 2) and (gap_change <= 0))
    decision = dict(relative_mae_reduction=gain, count_wins=wins, gap_mae_change=gap_change,
                    passed=passed, active="shrink" if passed else "tie")
    print("Prior MAE", primary.T.round(6).to_string(), decision, sep="\n", flush=True)
    return decision


def prospective(observed, ref, known, gap=False):
    protocol = "gap" if gap else "count"
    n, interval = (4, 12) if gap else (18, 2)
    return sm.project(np.arange(275, 293)[None], np.array([known]), observed, sp.ev.ORIGINS,
                      n, interval, train_lessons(observed, protocol, ref), ref)


def replay(observed, summary):
    """Use the archived ordering. Never select the reference using the current result."""
    values = pd.read_csv(sp.ten.OUTPUT / "scored_models.csv", index_col="version").reported
    if tuple(values.index) != OLD or values.loc[REF] != REFERENCE_SCORE:
        raise ValueError("Submission ledger changed")
    cached, rows = {}, []
    for j, candidate in enumerate(OLD[1:], 1):
        past = values.iloc[:j]
        benchmark = past.idxmax()
        known = past.loc[benchmark]
        if benchmark not in cached:
            cached[benchmark] = prospective(observed, NAMES.index(benchmark), known)
        pred, bands, _ = cached[benchmark]
        actual = values.loc[candidate]
        for method in (*sm.METHODS, "official", "val_delta", "sparse_delta"):
            if method == "official":
                forecast = summary.at[candidate, "val_pooled"]
            elif method in ("val_delta", "sparse_delta"):
                col = "val_pooled" if method == "val_delta" else "sparse"
                forecast = known + summary.at[candidate, col] - summary.at[benchmark, col]
            else:
                forecast = pred[method][0, j]
            lo, hi = bands[method][:, 0, j] if method in bands else (np.nan, np.nan)
            rows.append(dict(model=candidate, reference=benchmark, reference_score=known,
                             method=method, actual=actual, forecast=forecast, lo=lo, hi=hi,
                             abs_error=abs(forecast-actual), actual_gain=actual-known,
                             call=abs(forecast-known)>1e-12,
                             right=(forecast-known)*(actual-known)>0.,
                             covered=float(lo <= actual <= hi) if method in bands else np.nan))
    table = pd.DataFrame(rows)
    write(table, "historical")
    report = table.groupby("method").agg(mae=("abs_error","mean"), calls=("call","sum"),
                                          correct=("right","sum"), coverage=("covered","mean"))
    write(report.reset_index(), "historical_summary")
    print("Chronological retrospective", report.round(6).to_string(), sep="\n", flush=True)


def stress():
    """Original 18-date schedules. The 49-day fit is not used in the estimator."""
    days, names, w, p = sp.read(50)
    idx = sp.v8.schedules()-days[0]
    scores = sm.paired(w, p, idx)
    diff = scores-scores[:, [names.index(REF)]]
    report = pd.DataFrame(dict(model=names, gain=diff.mean(0), lo=np.quantile(diff,.1,axis=0),
                               hi=np.quantile(diff,.9,axis=0), positive=(diff > 0.).mean(0),
                               over_gap=(diff >= .65-REFERENCE_SCORE).mean(0)))
    old = pd.read_csv(sp.ten.OUTPUT/"stress.csv",index_col=0)
    for name in TEN:
        np.testing.assert_allclose(report.set_index("model").at[name,"gain"],old.at[name,"delta"],
                                   atol=1e-8, rtol=0)
    write(report, "stress")
    return report


def dates_diagnostic():
    rows = []
    for start in sp.ev.ORIGINS + (250,):
        dates, _, w, p = sp.read(start, start, min(start+49,274))
        diff = w-w[sm.B]
        mask = 1.-np.eye(len(dates))
        gain = diff.sum((1,2))/p.sum()
        loo = np.stack([sp.ev.quadratic(mask, x)/sp.ev.quadratic(mask, p) for x in diff])
        for j, name in enumerate(NAMES):
            if name == REF:
                continue
            intra = np.trace(diff[j])/p.sum()
            rows.append(dict(origin=start, model=name, pooled_gain=gain[j],
                             within_contribution=intra, cross_contribution=gain[j]-intra,
                             min_drop_one=loo[j].min(), max_drop_one=loo[j].max(),
                             fraction_positive=(loo[j]>0.).mean(),
                             largest_impact=np.max(abs(loo[j]-gain[j]))))
    write(pd.DataFrame(rows), "sensitivity")


def release():
    """Use only Train-based V8-B calibration. Never overwrite any V10 file."""
    shifts, b, dates, _ = export_v10.inference()
    test = pd.read_parquet(sp.sf.CACHE / "daily.parquet", columns=["persistence"]).loc[275:]
    candidate = sp.additions(shifts, test, b.to_numpy(), dates)
    cal = json.loads(export_v10.jb.RECORD.read_text(encoding="utf-8"))["calibration"]
    assert cal["slope"] > 0
    expected = json.loads((sp.ten.OUTPUT/"manifest.json").read_text(encoding="utf-8"))["submissions"]
    hashes = {}
    for name in TEN:
        path = sp.ten.OUTPUT/f"Submission_V10_{name}.csv"
        sha = export.sha256(path)
        if sha != expected[name]["sha256"]:
            raise ValueError(f"V10 file changed: {name}")
        hashes[name] = sha
    for name in NEW:
        path = OUT/f"Submission_V11_{name}.csv"
        with TemporaryDirectory() as folder:
            temp = Path(folder)/path.name
            prob = expit(cal["intercept"] + cal["slope"]*candidate[name])
            info = export.write_submission(temp, b.index, prob)
            if path.exists() and path.read_bytes() != temp.read_bytes():
                raise ValueError(f"Existing candidate changed: {path}")
            if not path.exists():
                path.write_bytes(temp.read_bytes())
            hashes[name] = info["sha256"]
    change = {k: (1.-kendalltau(b.to_numpy(), v).statistic)/2 for k, v in candidate.items()}
    return hashes, change


def forecasts(observed, decision, summary, small_fit):
    pred, bands, aux = prospective(observed, sm.B, REFERENCE_SCORE)
    sparse_pred = prospective(observed, sm.B, REFERENCE_SCORE, gap=True)[0]
    records = []
    for j, model in enumerate(NAMES):
        if model == REF:
            continue
        for method in sm.METHODS:
            lo, hi = bands[method][:, 0, j]
            k = "anchor" if method == "shrink" else method if method in aux["days"] else "paired"
            records.append(dict(model=model, method=method, forecast=pred[method][0,j],
                                gain=pred[method][0,j]-REFERENCE_SCORE, lo=lo, hi=hi,
                                gap_forecast=sparse_pred[method][0,j],
                                effective_days=aux["days"][k][0],
                                slope=aux["coeff"][j] if method == "shrink" else np.nan,
                                fallback=aux["fallback"][k][0]))
    all_models = pd.DataFrame(records)
    write(all_models, "transfer")
    sha, disagreement = release()
    chosen = decision["active"]
    panel = all_models.loc[all_models.method == chosen].set_index("model")
    stress_table = small_fit.set_index("model")
    ledger = []
    for name in TEN + NEW:
        lower, upper = panel.loc[name, ["lo", "hi"]]
        ledger.append(dict(version=name, sha256=sha[name], reference=REF, known=REFERENCE_SCORE,
                           method=chosen, projected=panel.at[name,"forecast"],
                           low80=lower, high80=upper, experimental_shrink=pred["shrink"][0,NAMES.index(name)],
                           projected_gap12=sparse_pred[chosen][0,NAMES.index(name)],
                           sparse_floor=summary.at[name,"worst_sparse"], frozen=summary.at[name,"frozen"],
                           stress_gain=stress_table.at[name,"gain"], changed_pairs=disagreement[name]))
    frame = pd.DataFrame(ledger)
    # Identical reruns are safe, a different forecast requires a new versioned filename.
    path = OUT/"pre_submission_20261214.csv"
    encoded = frame.to_csv(index=False, float_format="%.9f", lineterminator="\n").encode("utf-8")
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError("Frozen forecasts differ. Keep the original ledger and version the revision.")
    if not path.exists():
        path.write_bytes(encoded)
    print(frame.drop(columns="sha256").round(6).to_string(index=False))
    return export.sha256(path)


def run(rebuild=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if rebuild or not all((sp.CACHE/f"{k}.npz").exists() for k in (50,100,150,200,250)):
        sp.build()
    sm.history.cache_clear()
    table = sp.summary()
    write(table.rename_axis("model").reset_index(), "replication")
    observed = sm.states()
    decision = validation(observed)
    replay(observed, table)
    dates_diagnostic()
    short = stress()
    sha = forecasts(observed, decision, table, short)
    meta = dict(version="V11", seed=sm.SEED, reference=REF, score=REFERENCE_SCORE, features=sp.STATE,
                training_label_cutoffs=[48,98,148,198,248], estimation_last_label=248,
                decision=decision, families=dict(zip(NAMES,sp.FAMILIES)),
                validation_windows=WINDOWS, ledger_sha256=sha, methods=sm.METHODS,
                protocol_sha256=export.sha256(OUT/"protocol.md"),
                status="Recorded before any Kaggle V10 or V11 outcome. No leaderboard fit.",
                metrics=table.to_dict("index"))
    sp.v5.save_json(RECORD, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args().rebuild)
