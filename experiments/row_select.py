"""Pick the within-day (row) tower configuration against the daily-AUC diagnostic.

The day tower already clears the pooled gates; what remains is the validation daily AUC, which
is a within-day ordering statistic and therefore independent of the day tower and of the blend
weight: mixing a constant day score into a row score cannot reorder rows inside a day. So this
script measures each row configuration directly and picks one on daily AUC, reporting pooled AUC
as the guard rail.

Run: python -B experiments/row_select.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SourceCode"))

from two_tower import (DAILY, LAGS, NET, ROLLING_FOLDS, OFFICIAL_FOLD,  # noqa: E402
                       add_row_features, row_feature_list)

SEED = 20261207
CONFIGS = {
    "bin_shallow": dict(kind="binary", num_leaves=15, max_depth=4, n_estimators=120,
                        learning_rate=0.035, min_child_samples=500),
    "bin_deep": dict(kind="binary", num_leaves=31, max_depth=6, n_estimators=250,
                     learning_rate=0.03, min_child_samples=500),
    "rank_shallow": dict(kind="ranker", num_leaves=15, max_depth=4, n_estimators=120,
                         learning_rate=0.035, min_child_samples=500),
    "rank_deep": dict(kind="ranker", num_leaves=31, max_depth=6, n_estimators=250,
                      learning_rate=0.03, min_child_samples=500),
}


def make(config: dict, seed: int):
    params = dict(learning_rate=0.035, num_leaves=15, max_depth=4, n_estimators=120,
                  min_child_samples=500, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=20.0, n_jobs=-1, random_state=seed,
                  verbosity=-1, deterministic=True, force_col_wise=True)
    params.update({k: v for k, v in config.items() if k != "kind"})
    if config["kind"] == "binary":
        return LGBMClassifier(**params)
    return LGBMRanker(objective="lambdarank", **params)


def measure(frame: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    y = frame["label"].to_numpy()
    daily = [float(roc_auc_score(y[idx], scores[idx]))
             for _, idx in frame.groupby("date_enc", sort=True).indices.items()
             if len(np.unique(y[idx])) == 2]
    return {"pooled": float(roc_auc_score(y, scores)), "daily": float(np.mean(daily))}


def main() -> None:
    panel_cols = ["date_enc", "Stk_enc", *DAILY, *LAGS]
    net = pq.read_table(ROOT / "Features" / "network_features.parquet",
                        columns=["date_enc", "Stk_enc", *NET]).to_pandas()
    frames = {}
    for split in ("Train", "Validation"):
        df = pq.read_table(ROOT / f"{split}.parquet",
                           columns=panel_cols + ["label"]).to_pandas()
        df = df.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
        frames[split] = (add_row_features(df)
                         .sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True))
    del net
    train, val = frames["Train"], frames["Validation"]
    cols = row_feature_list(train)
    print(f"row features: {len(cols)}")

    results = {}
    for name, config in CONFIGS.items():
        folds = {}
        for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
            official = first == OFFICIAL_FOLD[0]
            period = "official" if official else f"{first}-{last}"
            fit = train["date_enc"] <= first - 2
            frame = val if official else train.loc[train["date_enc"].between(first, last)]
            model = make(config, SEED)
            if config["kind"] == "ranker":
                model.fit(train.loc[fit, cols], train.loc[fit, "label"],
                          group=train.loc[fit].groupby("date_enc").size().to_numpy())
                scores = model.predict(frame[cols])
            else:
                model.fit(train.loc[fit, cols], train.loc[fit, "label"])
                scores = model.predict_proba(frame[cols])[:, 1]
            folds[period] = measure(frame, scores)
            print(f"{name:14s} {period:>8s} pooled={folds[period]['pooled']:.5f} "
                  f"daily={folds[period]['daily']:.5f}", flush=True)
        rolling_daily = float(np.mean([folds[f"{a}-{b}"]["daily"] for a, b in ROLLING_FOLDS]))
        rolling_pooled = float(np.mean([folds[f"{a}-{b}"]["pooled"] for a, b in ROLLING_FOLDS]))
        results[name] = {"config": config, "folds": folds,
                         "rolling_daily": round(rolling_daily, 5),
                         "rolling_pooled": round(rolling_pooled, 5),
                         "val_daily": round(folds["official"]["daily"], 5),
                         "val_pooled": round(folds["official"]["pooled"], 5)}

    frame = pd.DataFrame({k: {"roll_pool": v["rolling_pooled"], "roll_daily": v["rolling_daily"],
                              "val_pool": v["val_pooled"], "val_daily": v["val_daily"]}
                          for k, v in results.items()}).T
    frame["val_daily_gate"] = frame["val_daily"] > 0.50353
    print("\nRow configurations (day tower not involved; daily AUC is blend-invariant):")
    print(frame.sort_values("val_daily", ascending=False)
          .to_string(float_format=lambda v: f"{v:.5f}"))
    out = ROOT / "experiments" / "row_select.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
