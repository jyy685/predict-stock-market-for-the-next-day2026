"""Build or verify one fixed V21 CSV. Local only, never sends a submission."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import dispersion_v12 as dm
import export_v10
import export_v12
import features_v14 as ft
import grid_v19 as grid
import joint_blend as jb
import market_export as export
import model_v14 as price
import numpy as np
import pandas as pd
import price_v14 as p
import stock_v12 as stock
import tilt_v21 as tilt
from scipy.special import expit, logit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

DEST = tilt.OUT / "Submission_V21_price_network.csv"
MANIFEST = tilt.OUT / "manifest.json"
PREDICTION = tilt.OUT / "pre_submission_20261215.csv"
COLS = price.BANDS["nongraph"] + grid.TICK + grid.FLOW
LAGS = [f"up_lag{k}" for k in range(5)]


def verify_decision():
    s = pd.read_csv(tilt.OUT / "summary.csv")
    chosen = s[s.model == "V21"].set_index("reference")
    if set(chosen.index) != {"V12", "V19"} or not chosen.checks.all():
        raise ValueError("The paired comparisons have not passed")
    if (
        (
            chosen[
                ["pooled", "daily", "sparse12", "four", "frozen", "val", "offset_pooled", "offset_sparse12"]
            ]
            <= 0
        )
        .any()
        .any()
    ):
        raise ValueError("Historical regression")
    null = pd.read_csv(tilt.OUT / "permutation.csv").set_index("period")
    if min(null.loc[["rolling", "validation"], "beats"]) < 95:
        raise ValueError("Network exposure control failed")
    f = pd.read_csv(tilt.OUT / "split_risk.csv")
    if (f["mean"] <= 0).any() or (f.win <= 0.5).any():
        raise ValueError("Draws do not support the new scores")
    if stock.SETTINGS["n_estimators"] != 64 or tilt.graph.DIM != 8:
        raise ValueError("Different model settings")
    return chosen.loc["V12"], f


def features(raw):
    if set(raw) != set(p.INPUTS) or raw.sample_id.duplicated().any():
        raise ValueError("Unexpected raw snapshot")
    panel = []
    persist = []
    for d, g in raw.groupby("date_enc"):
        f, _ = ft.snapshot(g)
        z, _ = grid.snapshot(g)
        np.testing.assert_array_equal(f.sample_id, z.sample_id)
        node = pd.concat([f, z[grid.TICK + grid.FLOW]], axis=1)
        panel.append(node)
        flags = g[LAGS].to_numpy(float)
        slopes = []
        for k in range(4):
            valid = (flags[:, k] >= 0) & (flags[:, k + 1] >= 0)
            a, b = (flags[valid & (flags[:, k + 1] == t), k] for t in (1, 0))
            slopes.append((a.mean() if len(a) else 0.0) - (b.mean() if len(b) else 0.0))
        persist.append(dict(date_enc=d, persistence=np.mean(slopes)))
    block = pd.concat(panel, ignore_index=True)
    np.testing.assert_array_equal(block.sample_id, raw.sample_id)
    if not np.isfinite(block[COLS]).all().all():
        raise ValueError("Unexpected feature value")
    return block, pd.DataFrame(persist).set_index("date_enc")


def observed_scores(obs):
    original = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    cal = original["calibration"]
    manifest = json.loads(export_v12.MANIFEST.read_text(encoding="utf-8"))
    if (
        original["candidate"] != "v6c_trend"
        or cal["slope"] <= 0
        or any(manifest["probability_mapping"][k] != cal[k] for k in ["intercept", "slope"])
        or manifest["submission"]["sha256"] != export.sha256(export_v12.DEST)
    ):
        raise ValueError("Prior CSV or mapping changed")
    base = jb.from_csv(jb.OUT, cal).loc[obs.sample_id].to_numpy()
    file = pd.read_csv(export_v12.DEST).set_index("sample_id")
    if not file.index.is_unique or len(file) != len(obs):
        raise ValueError("Different V12 row universe")
    old = (logit(file.loc[obs.sample_id, "label"].to_numpy()) - cal["intercept"]) / cal["slope"]
    return cal, base, old


def score(raw, past, persist, obs_raw, obs, context, origin, base):
    for r, panel in [(raw, past), (obs_raw, obs)]:
        np.testing.assert_array_equal(r.sample_id, panel.sample_id)
        np.testing.assert_array_equal(r.date_enc, panel.date_enc)
    if set(obs_raw).intersection(["label", "rate"]) or set(raw).intersection(["label", "rate"]):
        raise ValueError("Raw features may not contain outcomes")
    k = obs.date_enc.to_numpy() - obs.date_enc.min()
    expert = price.experts(past, obs, origin, COLS)
    core = price.mixed(base, expert, k)
    network = tilt.build_fit(raw, persist)
    new = tilt.apply(network, obs_raw, context, core)
    return core, new


def infer():
    # Extract price fields from the two approved partitions independently.
    raw = p.raw("Train")
    archive = p.raw("Test")
    np.testing.assert_array_equal(raw.date_enc.unique(), np.arange(250))
    np.testing.assert_array_equal(archive.date_enc.unique(), np.arange(275, 293))
    if len(raw) != 794935 or len(archive) != 57138 or raw.sample_id.isin(archive.sample_id).any():
        raise ValueError("Unexpected row universe")
    truth = pd.read_parquet("Train.parquet", columns=["sample_id", "label"])
    if truth.sample_id.duplicated().any() or not truth.label.isin([0, 1]).all():
        raise ValueError("Bad Train labels")
    train, persist = features(raw)
    obs, context = features(archive)
    train["label"] = truth.set_index("sample_id").loc[raw.sample_id, "label"].to_numpy(float)
    cal, base, old = observed_scores(obs)
    core, new = score(raw, train, persist, archive, obs, context, 275, base)
    k = obs.date_enc.to_numpy() - 275
    mu, _, sd = stock.center(old, k)
    m, _, s = stock.center(new, k)
    np.testing.assert_allclose(mu, m, atol=1e-9, rtol=0)
    np.testing.assert_allclose(sd, s, atol=1e-9, rtol=0)
    if not np.array_equal(rankdata(mu), rankdata(m)):
        raise ValueError("Daily means reordered")

    def count(before):
        return sum(int(np.sum(rankdata(before[k == j]) != rankdata(new[k == j]))) for j in range(18))

    record = dict(
        name="V21",
        train=[0, 249],
        train_rows=len(train),
        inference=[275, 292],
        decision=export.sha256(tilt.OUT / "decision.md"),
        columns=COLS,
        parameters=stock.SETTINGS,
        graph_dimensions=8,
        tilt_weight=0.2,
        market_weight="sigmoid(V8-B mean)",
        probability_mapping={c: cal[c] for c in ["intercept", "slope"]},
        source_sha256=export.sha256(jb.OUT / "Submission.csv"),
        baseline_sha256=export.sha256(export_v12.DEST),
        changed_ranks_vs_V12=count(old),
        changed_ranks_vs_V19=count(core),
        maximum_mean_error=float(abs(mu - m).max()),
        maximum_sd_error=float(abs(sd - s).max()),
        full_panel_rank_bound=export_v10.bound(old, new),
    )
    return obs.sample_id, expit(cal["intercept"] + cal["slope"] * new), record


def run(release=False):
    stats, risks = verify_decision()
    ids, prob, record = infer()
    with TemporaryDirectory(dir=tilt.OUT) as td:
        folder = Path(td)
        csv, meta, plan = (folder / t.name for t in [DEST, MANIFEST, PREDICTION])
        record["submission"] = export.write_submission(csv, ids, prob)
        meta.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        subset = risks[
            (risks.reference == "V12")
            & (risks.scope == "historical18")
            & (risks.unit == "by_day")
            & (risks.split == "all")
        ]
        delta = float(subset.iloc[0]["mean"])
        forecast = dict(
            version="V21_price_network",
            file=DEST.name,
            sha256=export.sha256(csv),
            reference="V12",
            public_reference=0.64564,
            benchmark_forecast=0.64564,
            rolling_delta=stats.pooled,
            sparse12_delta=stats.sparse12,
            historical18_delta=delta,
            validation_delta=stats.val,
            shadow_forecast=0.64564 + delta,
        )
        dm.save_csv(pd.DataFrame([forecast]), plan.name, folder)
        for src, tgt in ((csv, DEST), (meta, MANIFEST), (plan, PREDICTION)):
            if tgt.exists() and export.sha256(src) != export.sha256(tgt):
                raise ValueError(f"Existing archive differs: {tgt}")
            if not release and not tgt.exists():
                raise ValueError("Missing archive. First build requires --release")
        for src, tgt in ((csv, DEST), (meta, MANIFEST), (plan, PREDICTION)):
            if not tgt.exists():
                src.rename(tgt)
    print(json.dumps(forecast, indent=2, ensure_ascii=False))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args().release)
