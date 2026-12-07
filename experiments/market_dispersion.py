"""Check whether within- or between-industry dispersion explains the market score.

Run with the previous factor experiment's dependency environment:
python -B market_dispersion.py --data DATA --factor-project FACTOR_PROJECT --sector-features SECTOR_PARQUET

SECTOR_PARQUET is sector_project/Features/industry_analyst_features.parquet.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


KEYS = ["date_enc", "Stk_enc"]
MODELS = {
    "all_stock_iqr": ["all_stock_iqr"],
    "classified_stock_iqr": ["classified_stock_iqr"],
    "within_industry": ["within_industry_sd"],
    "between_industries": ["between_industries_sd"],
    "within_and_between": ["within_industry_sd", "between_industries_sd"],
}


def daily_inputs(panel, groups):
    frame = panel.merge(groups, on=KEYS, how="left", validate="one_to_one")
    if frame["industry_group"].isna().any():
        raise ValueError("Industry keys do not cover the panel")
    all_days = frame.groupby("date_enc", sort=True)
    daily = all_days["label"].agg(["sum", "size"])
    all_moves = all_days["feature013"]
    daily["all_stock_iqr"] = all_moves.quantile(0.75) - all_moves.quantile(0.25)
    classified = frame.loc[frame["industry_group"] >= 0].copy()
    by_day = classified.groupby("date_enc", sort=True)["feature013"]
    by_industry = classified.groupby(["date_enc", "industry_group"], sort=True)["feature013"]
    move = classified["feature013"].astype(float)
    group_mean = by_industry.transform("mean").astype(float)
    day_mean = by_day.transform("mean").astype(float)
    within_var = ((move - group_mean) ** 2).groupby(classified["date_enc"]).mean()
    between_var = ((group_mean - day_mean) ** 2).groupby(classified["date_enc"]).mean()
    total_var = move.groupby(classified["date_enc"]).var(ddof=0)
    if not np.allclose(within_var + between_var, total_var, atol=1e-7, rtol=0):
        raise ValueError("Industry decomposition does not reconcile to total classified variance")
    daily["classified_stock_iqr"] = by_day.quantile(0.75) - by_day.quantile(0.25)
    daily["within_industry_sd"] = np.sqrt(within_var)
    daily["between_industries_sd"] = np.sqrt(between_var)
    daily["classification_coverage"] = by_day.size() / daily["size"]
    if daily.isna().any().any():
        raise ValueError("A trading date is missing industry measurements")
    return daily


def run(data, factor_project, sector_features, output):
    sys.path.insert(0, str(factor_project / "SourceCode"))
    from experiment import TRAIN_FOLDS, save_json
    from market_ablation import count_auc

    groups = pq.read_table(sector_features, columns=KEYS + ["industry_group"]).to_pandas()
    read_columns = KEYS + ["feature013", "label"]
    panels = [pq.read_table(data / f"{split}.parquet", columns=read_columns).to_pandas()
              for split in ("Train", "Validation")]
    train, official = [daily_inputs(panel, groups) for panel in panels]
    saved = pd.read_csv(factor_project / "Results" / "market_ablation.csv")
    baseline = saved.loc[saved["variant"] == "iqr_only"].set_index("period")["pooled_auc"]
    all_results, coverage = {}, {}
    for first, last in (*TRAIN_FOLDS, (250, 274)):
        period = "official" if first == 250 else f"{first}-{last}"
        fit = train.loc[:first - 2]
        held = official if first == 250 else train.loc[first:last]
        panel = panels[1] if first == 250 else panels[0].loc[panels[0]["date_enc"].between(first, last)]
        label_rate = held["sum"] / held["size"]
        target = logit((fit["sum"] + 0.5) / (fit["size"] + 1.0))
        coverage[period] = float(held["classification_coverage"].mean())
        results = {}
        for name, columns in MODELS.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(fit[columns], target)
            scores = pd.Series(model.predict(held[columns]), index=held.index)
            auc = count_auc(scores.to_numpy(), held["sum"].to_numpy(), held["size"].to_numpy())
            full_auc = roc_auc_score(panel["label"], panel["date_enc"].map(scores))
            if not np.isclose(auc, full_auc, atol=1e-12, rtol=0):
                raise ValueError("Daily count AUC disagrees with row-level AUC")
            results[name] = {
                "pooled_auc": auc, "day_spearman": float(spearmanr(scores, label_rate).statistic),
                "standardized_coefficients": dict(zip(columns, model[-1].coef_.tolist())),
            }
        if not np.isclose(results["all_stock_iqr"]["pooled_auc"], baseline[period], atol=1e-12, rtol=0):
            raise ValueError("Full-market IQR does not reproduce the previous benchmark")
        all_results[period] = results
        print(period, pd.DataFrame(results).loc[["pooled_auc", "day_spearman"]].to_string(), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {"periods": all_results, "classification_coverage": coverage,
                       "definition": ("Stock-weighted decomposition of same-day cross-sectional variance "
                                      "among classifiable stocks, with standard deviations entered as predictors. "
                                      "All stocks remain in the next-day target and AUC population."),
                       "ridge_alpha": 10, "all_models_daily_auc": 0.5})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--factor-project", required=True, type=Path)
    parser.add_argument("--sector-features", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("market_dispersion_auc.json"))
    args = parser.parse_args()
    run(args.data, args.factor_project, args.sector_features, args.output)
