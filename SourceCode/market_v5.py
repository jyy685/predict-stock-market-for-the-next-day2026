"""End-to-end V5/V6 experiments, model export and deterministic scoring.

Run from the repository root, with all Git LFS panel and network files available.
"""
import argparse
import json
import platform
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
import sklearn
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

import graph_pairs as gp
import two_tower as tt
import snapshot_features as sf
from market_models import Forecast, within_day, FOLLOWUP
from market_evaluation import ORIGINS, evaluate, aggregate, select, calibrate, DRAW_COUNT

CACHE = sf.CACHE
OUT = Path("Results/V5")
FOLDS = [("100", 100, 149), ("150", 150, 199), ("200", 200, 249),
         ("frozen", 150, 249), ("250", 250, 274)]


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2,
                               default=lambda x: x.item()), encoding="utf-8")


def prepare():
    import dynamic_graph_v4 as v4
    import market_neural
    gp.cache_rows()
    gp.cache_graph()
    df = v4.load()
    v4.sample(df)
    v4.train(df)
    del df
    sf.build()
    market_neural.run()


def aligned_rank(origin, block):
    rows = pd.read_parquet(gp.OUT / f"rows{origin}.parquet")
    assert np.array_equal(block.sample_id, rows.sample_id)
    if origin != 275:
        np.testing.assert_array_equal(block.label, rows.label)
    return rows.rank_z.to_numpy()


def controls(day, block, origin, rank, scores):
    table = pd.read_csv(gp.OUT / "daily.csv", index_col="day")
    for c in tt.DISPERSION:
        table[c] = day["base_" + c]
    date = block.date_enc.to_numpy()
    level = gp.scores(table, origin - 2)["anchored_contrast"]
    scores["v3"] = level[date] + .05 * rank
    group = date - date[0]
    neural = np.load(Path("outputs/graph_v4") / f"dynamic{origin}.npy").mean(0).astype(float)
    graph = within_day(neural, group)
    scores["v4"] = scores["day_only"] + .05 * within_day(.75 * rank + .25 * graph, group)


def score_folds(day, rows):
    metrics, boot, oof, label, day_log = {}, {}, {}, {}, []
    for origin in (*ORIGINS, 250):
        cutoff = origin - 2
        end = {100: 249, 150: 199, 200: 249, 250: 274}[origin]
        fit = rows.loc[rows.date_enc <= cutoff]
        target = rows.loc[rows.date_enc.between(origin, end)]
        print("fit", origin, "last label date", cutoff, "rows", len(fit), flush=True)
        forecast = Forecast().fit(day.loc[:cutoff], fit)
        z = aligned_rank(origin, target)
        obs = target.drop(columns="label")
        available = day.loc[origin:end].drop(columns=["rate", "stay", "bounce"])
        with np.load(CACHE / f"neural_{origin}.npz") as neural:
            predictions = forecast.predict(available, obs, z, neural)
        controls(day, target, origin, z, predictions)
        for name, first, last in FOLDS:
            if (100 if name == "frozen" else int(name)) != origin:
                continue
            mask = target.date_enc.between(first, last).to_numpy()
            test = {k: v[mask] for k, v in predictions.items()}
            y = target.label.to_numpy()[mask]
            dates = target.date_enc.to_numpy()[mask]
            stats, dist, levels, daily = evaluate(y, dates, test, first + last)
            metrics[name], boot[name] = stats, dist
            if name != "frozen":
                oof[name], label[name] = test, y
            for key in stats:
                for date, value, auc in zip(range(first, last + 1), levels[key], daily[key]):
                    day_log.append([name, date, key, value, auc, day.rate.loc[date]])
            print("scored", name, len(test), round(stats["base"]["pooled"], 6), flush=True)
    summary = aggregate(metrics, boot)
    first_pass = select({k: v for k, v in summary.items() if k not in FOLLOWUP})
    choice = select(summary)
    choice["initial"] = {k: v for k, v in first_pass.items() if k != "utility"}
    choice["followup"] = list(FOLLOWUP)
    pd.DataFrame(day_log, columns=["fold", "date_enc", "variant", "level", "daily_auc", "actual"]).to_csv(
        CACHE / "daily_diagnostics.csv", index=False)
    return summary, metrics, choice, oof, label


def check_reference(summary):
    saved = json.loads(Path("experiments/dynamic_graph_v4.json").read_text(encoding="utf-8"))
    for name, old in [("old_beta", "baseline"), ("base", "low_beta"), ("v4", saved["selected"])]:
        for key, column in [("rolling", "pooled"), ("daily", "daily"), ("sparse", "sparse"),
                            ("worst_sparse", "worst_sparse"), ("frozen", "frozen_sparse"),
                            ("val_pooled", "val_pooled"), ("val_daily", "val_daily")]:
            np.testing.assert_allclose(summary[name][key], saved["summary"][old][column], rtol=0, atol=2e-5)
    v3 = json.loads(Path("experiments/graph_pairs.json").read_text(encoding="utf-8"))
    keys = ["rolling", "sparse", "worst_sparse", "frozen", "val_pooled", "val_daily"]
    np.testing.assert_allclose([summary["v3"][k] for k in keys], v3["summary"][v3["candidate"]], atol=1e-6)


def estimate_calibration(oof, label, key):
    train = np.concatenate([oof[str(k)][key] for k in ORIGINS])
    y = np.concatenate([label[str(k)] for k in ORIGINS])
    intercept, slope = calibrate(train, y)
    val = oof["250"][key]
    result = {"intercept": intercept, "slope": slope}
    for name, values in [("raw", val), ("calibrated", intercept + slope * val)]:
        p = expit(values)
        result[name] = {"logloss": log_loss(label["250"], p), "brier": brier_score_loss(label["250"], p),
                        "auc": roc_auc_score(label["250"], p)}
    return result


def report(day, rows):
    from market_audit import archive_neural, stress_test
    OUT.mkdir(exist_ok=True, parents=True)
    train = day.iloc[:250]
    summary, metrics, choice, oof, label = score_folds(day, rows)
    check_reference(summary)
    focus = list(dict.fromkeys(["base", "v3", "v4", "ridge100", choice["selected"],
                                choice["v5_research"], choice["v6_research"], "full", "v6_blend",
                                "v5_integrated", *FOLLOWUP]))
    calibration = {key: estimate_calibration(oof, label, key) for key in focus}
    score_corr = pd.DataFrame({k: oof["250"][k] for k in focus}).corr(method="spearman")
    table = pd.DataFrame(summary).T
    table.index.name = "model"
    table.to_csv(OUT / "metrics.csv", float_format="%.9f", lineterminator="\n")
    audit = {"train_rows": int(train.n.sum()), "anchor_verified_rows": int(train.matches.sum()),
             "eligible_anchor_rows": int(train.close_anchor_rows.sum()), "mode_fallback_days": int(train.use_mode.sum()),
             "liq_sd_near_one": int((abs(train.base_liq_sd - 1) < .001).sum()),
             "masked_up0": int(train.missing0.sum()),
             "mean_relabelled_fraction": train.filter(like="_rewired").mean().to_dict(),
             "mean_multiple_edge_coverage": train.overlap_coverage.mean(),
             "train_continuation_gap": (train.stay - train.bounce).mean(),
             "validation_continuation_gap": (day.stay - day.bounce).loc[250:274].mean()}
    result = {"versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                           "scipy": scipy.__version__, "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__},
              "seeds": {"graph": sf.SEED, "ranker": tt.SEEDS, "neural": [41, 73, 109]},
              "bootstrap": {"block_days": 5, "draws": DRAW_COUNT},
              "audit": audit, "decision": choice, "calibration": calibration, "summary": summary,
              "validation_spearman": score_corr.to_dict(), "folds": metrics}
    save_json(Path("experiments/market_v5.json"), result)
    save_json(OUT / "robustness.json", stress_test(day, label, oof))
    archive_neural(Path("Model/V5/v6_controls.zip"), result["seeds"]["neural"])
    print("DECISION", {k: v for k, v in choice.items() if k != "utility"})
    print(table[["rolling", "sparse", "frozen", "val_pooled", "val_daily", "large_gap_loss"]].round(6))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "evaluate", "export", "predict"], default="all")
    args = parser.parse_args()
    if args.stage == "all":
        prepare()
    if args.stage == "predict":
        day, rows = sf.build(test_only=True)
    else:
        day = pd.read_parquet(CACHE / "daily.parquet")
        rows = pd.read_parquet(CACHE / "rows.parquet")
    with threadpool_limits(limits=1, user_api="blas"):
        if args.stage in ("all", "evaluate"):
            report(day, rows)
        if args.stage in ("all", "export", "predict"):
            from market_export import export
            export(day, rows, refit=args.stage != "predict")


if __name__ == "__main__":
    main()
