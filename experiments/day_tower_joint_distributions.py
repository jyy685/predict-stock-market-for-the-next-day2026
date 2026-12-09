"""Test four day towers against the same stock tower and frozen long-gap fit.

python -B day_tower_joint_distributions.py --data DATA --tower-source TWO_TOWER_PY

Optionally pass --reference AUDIT_JSON to verify the submitted baseline scores.
All new features are computed from a single day's observable stock panel and
industry graph. The unlabeled test block is not needed for this experiment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market_stock_interactions import (
    BETA,
    PHASES,
    industry_snapshots,
    market_levels,
    module_at,
    score_auc,
)


JOINT = ("turnover_up_minus_down", "high_turnover_lower_tail", "move_turnover_rank_corr",
         "large_minus_small_breadth")
INDUSTRY = ("up_majority_industry_share", "industry_breadth_sd", "equal_minus_weighted_industry_breadth",
            "industry_downside_concentration")
VARIANTS = {"baseline": (), "joint": JOINT, "industry": INDUSTRY, "joint_industry": JOINT + INDUSTRY}
RIDGE_ALPHA = 30.0
MIN_INDUSTRY_STOCKS = 10
LONG_FIRST, LONG_LAST = 150, 249


def load_panel(data, split, net, tower):
    columns = ["sample_id", "date_enc", "Stk_enc", *tower.DAILY, *tower.LAGS, "label"]
    frame = pq.read_table(data / f"{split}.parquet", columns=columns).to_pandas()
    frame = frame.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
    if frame["sample_id"].duplicated().any() or frame["sh_deg"].isna().any():
        raise ValueError(f"{split}: duplicate sample ID or missing same-day network information")
    return tower.add_row_features(frame).sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)


def joint_features(frame):
    day = frame["date_enc"]
    rank_columns = ["feature013", "feature011", "feature012"]
    ranks = frame.groupby("date_enc", sort=True)[rank_columns].rank(pct=True)
    ranks.index = frame.index
    up = frame["up_lag0"].where(frame["missing_up_lag0"].eq(0))
    turnover = frame["feature011"]
    up_turn = turnover.where(up.eq(1)).groupby(day).mean()
    down_turn = turnover.where(up.eq(0)).groupby(day).mean()
    high_turn = ranks["feature011"] > 0.8
    lower_tail = ranks["feature013"].le(0.1).astype(float).where(high_turn)
    large_breadth = up.where(ranks["feature012"].gt(0.8)).groupby(day).mean()
    small_breadth = up.where(ranks["feature012"].le(0.2)).groupby(day).mean()
    ranked_pair = ranks[["feature013", "feature011"]]
    rank_corr = ranked_pair.groupby(day).apply(
        lambda g: g["feature013"].corr(g["feature011"]), include_groups=False
    )
    return pd.DataFrame(dict(zip(JOINT, [
        up_turn - down_turn, lower_tail.groupby(day).mean(), rank_corr, large_breadth - small_breadth,
    ], strict=True)))


def industry_features(frame, groups):
    records, coverages = [], []
    for date, cohort in frame.groupby("date_enc", sort=True):
        membership = cohort["Stk_enc"].map(groups[date])
        observed = cohort["missing_up_lag0"].eq(0)
        up = cohort.loc[observed, "up_lag0"]
        counts = up.groupby(membership[observed]).agg(["sum", "size"])
        counts = counts.loc[counts["size"] >= MIN_INDUSTRY_STOCKS]
        if len(counts) < 2:
            raise ValueError(f"Indeterminate industry distribution at date {date}")
        share = counts["size"] / counts["size"].sum()
        downside = counts["size"] - counts["sum"]
        if downside.sum() <= 0:
            raise ValueError(f"No declining stocks in industries at date {date}")
        breadth = counts["sum"] / counts["size"]
        records.append((date, float(breadth.gt(0.5).mean()), float(breadth.std(ddof=0)),
                        float(breadth.mean() - np.sum(breadth * share)),
                        float(0.5 * (downside / downside.sum() - share).abs().sum())))
        coverages.append((int(date), len(counts), float(counts["size"].sum() / observed.sum())))
    result = pd.DataFrame(records, columns=("date_enc", *INDUSTRY)).set_index("date_enc")
    log = [{"date_enc": d, "included_industries": n, "classified_coverage": coverage}
           for d, n, coverage in coverages]
    return result, log


def corrected_market_scores(table, baseline, fit_dates):
    """Fit small additive corrections to the existing head's training residuals."""
    fit = table.loc[fit_dates]
    x0 = baseline.loc[fit_dates].to_numpy().reshape(-1, 1)
    y = logit((fit["rate"] * fit["n"] + 0.5) / (fit["n"] + 1))
    prior = Ridge(alpha=10.0).fit(x0, y)
    error = y - prior.predict(x0)
    scores, coef = {"baseline": baseline}, {}
    for name, columns in VARIANTS.items():
        if not columns:
            continue
        cols = list(columns)
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(fit[cols], error)
        scores[name] = baseline + model.predict(table[cols])
        coef[name] = dict(zip(cols, model[-1].coef_.tolist(), strict=True))
    return scores, coef


def measure(target, row_score, levels):
    dates = target["date_enc"]
    y = target["label"].to_numpy()
    stats = {key: score_auc(dates.to_numpy(), y, expit(dates.map(level).to_numpy() + BETA * row_score))
             for key, level in levels.items()}
    for value in stats.values():
        np.testing.assert_allclose(value["daily_auc"], stats["baseline"]["daily_auc"], rtol=0, atol=1e-12)
    return stats


def summary(rolling, frozen):
    results = {}
    for group in VARIANTS:
        blocks = [m[group] for m in rolling.values()]
        sparse = [m["sparse_pooled_auc"] for m in blocks]
        pooled = [m["pooled_auc"] for m in blocks]
        gain = sum(v > r["baseline"]["sparse_pooled_auc"] for v, r in zip(sparse, rolling.values(), strict=True))
        results[group] = {"rolling_pooled_auc": float(np.mean(pooled)), "worst_pooled_auc": min(pooled),
                          "rolling_sparse_auc": float(np.mean(sparse)), "worst_sparse_auc": min(sparse),
                          "positive_sparse_folds": gain, "frozen_gap_pooled_auc": frozen[group]["pooled_auc"],
                          "frozen_gap_sparse_auc": frozen[group]["sparse_pooled_auc"]}
    base = results["baseline"]
    accepted = [name for name, v in results.items() if name != "baseline"
                and v["positive_sparse_folds"] >= 2
                and v["rolling_pooled_auc"] >= base["rolling_pooled_auc"]
                and v["rolling_sparse_auc"] > base["rolling_sparse_auc"]
                and v["worst_sparse_auc"] >= base["worst_sparse_auc"]
                and v["frozen_gap_sparse_auc"] >= base["frozen_gap_sparse_auc"]]
    winner = max(accepted, key=lambda name: results[name]["rolling_sparse_auc"]) if accepted else "baseline"
    return results, accepted, winner


def compact(table):
    return pd.DataFrame(table).T[["pooled_auc", "daily_auc", "sparse_pooled_auc"]].to_string()


def run(data, source, output, reference):
    tower = module_at(source)
    net = pq.read_table(data / "Features" / "network_features.parquet",
                        columns=["date_enc", "Stk_enc", *tower.NET]).to_pandas()
    train, val = (load_panel(data, split, net, tower) for split in ("Train", "Validation"))
    del net
    all_rows = pd.concat([train, val], ignore_index=True)
    dates = sorted(all_rows["date_enc"].unique())
    print("Building same-day industry groups from the supplied relation file", flush=True)
    groups = industry_snapshots(data, dates)
    industrial, coverage = industry_features(all_rows, groups)
    table = tower.build_day_table(all_rows).join(joint_features(all_rows)).join(industrial)
    if not np.array_equal(table.index, np.arange(275)) or not np.isfinite(table[list(JOINT + INDUSTRY)]).all().all():
        raise ValueError("Incomplete date panel or non-finite same-day features")
    del all_rows, groups

    expected = json.loads(reference.read_text(encoding="utf-8")) if reference else None
    cols = tower.row_feature_list(train)
    periods, coefficients = {}, {}
    frozen = None
    for first, last in (*tower.ROLLING_FOLDS, tower.OFFICIAL_FOLD):
        official = first == tower.OFFICIAL_FOLD[0]
        period = "official" if official else f"{first}-{last}"
        if official:
            rolling, eligible, selected = summary(periods, frozen)
            print(f"Rolling and long-gap selection: {selected}; eligible: {eligible}", flush=True)
        fit_rows = train.loc[train["date_enc"].le(first - 2)]
        fit_dates = table.index[table.index <= first - 2]
        target = val if official else train.loc[train["date_enc"].between(first, last)]
        baseline = market_levels(tower, table, fit_dates)
        market, coef = corrected_market_scores(table, baseline, fit_dates)
        coefficients[period] = coef
        print(f"{period}: train through {first - 2}; one shared individual ranker ensemble", flush=True)
        row_models = tower.fit_row_tower(fit_rows, cols, "ranker_shallow")
        rank = tower.within_day_z(target, tower.score_rows(row_models, target, cols, "ranker_shallow"))
        result = measure(target, rank, market)
        if expected is not None:
            prior = expected["periods"][period]["dispersion_only"]
            np.testing.assert_allclose([result["baseline"][k] for k in ("pooled_auc", "daily_auc", "sparse_pooled_auc")],
                                       [prior[k] for k in ("pooled_auc", "daily_auc", "sparse_pooled_auc_offset_mean")],
                                       rtol=0, atol=1e-12)
        periods[period] = result
        print(compact(result), flush=True)

        if first == tower.ROLLING_FOLDS[0][0]:
            # Freeze the same fit and CDF after date 98, without refitting through the gap.
            held = train.loc[train["date_enc"].between(LONG_FIRST, LONG_LAST)]
            held_rank = tower.within_day_z(held, tower.score_rows(row_models, held, cols, "ranker_shallow"))
            frozen = measure(held, held_rank, market)
            print(f"Frozen after {first - 2}, evaluated on {LONG_FIRST}–{LONG_LAST}:\n{compact(frozen)}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "periods": periods, "frozen_gap": frozen, "rolling_summary": rolling, "accepted": eligible,
        "selected": selected, "ridge_coefficients": coefficients, "industry_daily_coverage": coverage,
        "settings": {"fixed_stock_weight": BETA, "new_input_groups": VARIANTS, "ridge_alpha": RIDGE_ALPHA,
                     "frozen_fit_dates": [0, int(tower.ROLLING_FOLDS[0][0] - 2)],
                     "frozen_evaluation_dates": [LONG_FIRST, LONG_LAST],
                     "sparse_period": PHASES, "minimal_stocks_per_industry": MIN_INDUSTRY_STOCKS,
                     "baseline_reproduced": reference is not None,
                     "selection_rule": "Require sparse gains in at least two rolling folds and no decline in the "
                                       "rolling pooled mean, worst sparse fold or frozen-gap sparse AUC. "
                                       "Among eligible variants maximize rolling sparse mean. "
                                       "Official validation is excluded from selection."}
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tower-source", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("day_tower_joint_distributions_auc.json"))
    args = parser.parse_args()
    run(args.data, args.tower_source, args.output, args.reference)
