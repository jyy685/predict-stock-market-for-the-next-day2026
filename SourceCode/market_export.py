"""Train-only deployment and inference. Run via market_v5.py from the project root."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

import graph_pairs as gp
import two_tower as tt
from market_models import Forecast
from snapshot_features import CACHE

MODEL = Path("Model/V5")
RESULT = Path("Results/V5")
TEMPLATE = Path("Submission_sample.csv")
MARKET = MODEL / "forecast.joblib"
RANKER = MODEL / "ranker.joblib"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_final(day, rows):
    experiment = json.loads(Path("experiments/market_v5.json").read_text(encoding="utf-8"))
    decision = experiment["decision"]
    model = Forecast().fit(day.loc[:249], rows.loc[rows.date_enc < 250])
    train = gp.panel("Train")
    assert train.date_enc.max() == model.cutoff == 249
    assert np.array_equal(train.sample_id, rows.loc[rows.date_enc < 250, "sample_id"])
    cols = tt.row_feature_list(train)
    models = tt.fit_row_tower(train, cols, "ranker_shallow")
    names = list(dict.fromkeys([decision["selected"], "base", "ridge100", "full",
                               "guard_combined", decision["v5_research"], decision["v6_research"]]))
    calibration = {k: {p: experiment["calibration"][k][p] for p in ("intercept", "slope")}
                   for k in names}
    payload = dict(model=model, calibration=calibration, selected=decision["selected"])
    MODEL.mkdir(parents=True, exist_ok=True)
    joblib.dump((models, cols), RANKER, compress=("lzma", 5))
    joblib.dump(payload, MARKET, compress=("lzma", 5))


def write_submission(path, ids, probabilities):
    data = pd.DataFrame({"sample_id": ids, "label": probabilities})
    sample = pd.read_csv(TEMPLATE, usecols=["sample_id"])
    out = sample.merge(data, on="sample_id", how="left", sort=False, validate="1:1")
    if len(out) != len(data) or len(out) != 57138:
        raise ValueError("Incorrect submission size")
    tt.validate_submission(out, TEMPLATE)
    out.to_csv(path, index=False, float_format="%.12f", lineterminator="\n")
    check = tt.validate_submission(pd.read_csv(path), TEMPLATE)
    return {**check, "sha256": sha256(path)}


def export(day, rows, refit):
    if refit:
        fit_final(day, rows)
    # Always score from the serialized artifacts, including on the training run.
    saved = joblib.load(MARKET)
    models, cols = joblib.load(RANKER)
    assert saved["model"].cutoff == 249
    test = day.loc[275:].drop(columns=["rate", "stay", "bounce"], errors="ignore")
    block = rows.loc[rows.date_enc >= 275].drop(columns="label", errors="ignore")
    panel = gp.panel("Test")
    assert np.array_equal(block.sample_id, panel.sample_id)
    assert np.array_equal(block.date_enc, panel.date_enc)
    rank = tt.within_day_z(panel, tt.score_rows(models, panel, cols, "ranker_shallow"))
    if refit:
        old = pd.read_parquet(gp.OUT / "rows275.parquet")
        np.testing.assert_array_equal(old.sample_id, panel.sample_id)
        np.testing.assert_allclose(old.rank_z, rank, rtol=0, atol=1e-10)
    scores = saved["model"].predict(test, block, rank)
    selected = saved["selected"]
    RESULT.mkdir(parents=True, exist_ok=True)
    alternatives = CACHE / "candidates"
    alternatives.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name, cal in saved["calibration"].items():
        assert cal["slope"] > 0
        prob = expit(cal["intercept"] + cal["slope"] * scores[name])
        path = RESULT / "Submission.csv" if name == selected else alternatives / f"{name}.csv"
        checks[name] = write_submission(path, panel.sample_id, prob)
    manifest = {"selected": selected, "fit": "Train 0-249", "calibration": "Train OOF 100-249",
                "inference": "Test 275-292", "models_sha256": {p.name: sha256(p) for p in (MARKET, RANKER)},
                "submission": checks.pop(selected), "local_alternatives": checks}
    if refit:
        (RESULT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elif (RESULT / "manifest.json").is_file():
        reference = json.loads((RESULT / "manifest.json").read_text(encoding="utf-8"))
        if reference["submission"]["sha256"] != manifest["submission"]["sha256"]:
            raise RuntimeError("Submission differs from the saved export. Check input versions and environment.")
    print("Validated", selected, manifest["submission"], flush=True)
