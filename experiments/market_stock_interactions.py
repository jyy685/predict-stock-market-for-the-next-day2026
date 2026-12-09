"""Evaluate three ways to join the submitted day and stock towers.

Run against the reviewed two_tower.py from commit 0d88e9a:
python -B market_stock_interactions.py --data DATA --tower-source SOURCE
python -B market_stock_interactions.py --data DATA --tower-source SOURCE --reference AUDIT_JSON
python -B market_stock_interactions.py --data DATA --tower-source SOURCE --industry-check

The official validation dates are scored after the rolling comparison and never
enter a fit or the candidate eligibility rule. Train/validation panels are read;
the experiment does not need the unlabeled test panel. Run the industry check
after the main experiment to add a sensitivity-only variant to the same JSON.
"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BETA = 0.25
BETA_AGREE = 0.125
BETA_DISAGREE = 0.375
EXPERT_WEIGHT = 0.25
SENSITIVITY_WEIGHT = 0.25
SHRINK_DAYS = 40
PHASES = 12
METHODS = ("dynamic", "experts", "sensitivity")
VARIANTS = {"fixed": ()}
for dimension in range(1, len(METHODS) + 1):
    VARIANTS.update({"+".join(group): group for group in combinations(METHODS, dimension)})


def module_at(path):
    spec = spec_from_file_location("course_two_tower", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the reviewed tower: {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def today_inputs(raw, lag_columns):
    """Snapshot channels. Every lag refers to a session already visible on the same row."""
    records = []
    for date, group in raw.groupby("date_enc", sort=True):
        moves = group["feature013"].to_numpy(dtype=float)
        lags = group[lag_columns].to_numpy()
        current = lags[:, 0]
        good = (current >= 0) & (moves != 0) & np.isfinite(moves)
        order = np.argsort(moves[good], kind="stable")
        z, labels = moves[good][order], current[good][order]
        cuts = np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1, len(z)]
        ups_before = np.r_[0, labels.cumsum()][cuts]
        errors = ups_before + (len(z) - labels.sum()) - (cuts - ups_before)
        point = cuts[np.argmin(errors)]
        if not 0 < point < len(z):
            raise ValueError(f"No interior market break-even cutoff for date {date}")
        level = -(z[point - 1] + z[point]) / 2

        previous, latest = lags[:, 1:], lags[:, :-1]
        valid = (previous >= 0) & (latest >= 0)
        prior_up, prior_down = valid & (previous == 1), valid & (previous == 0)
        p_up_after_up = ((prior_up & (latest == 1)).sum() + 0.5) / (prior_up.sum() + 1)
        p_up_after_down = ((prior_down & (latest == 1)).sum() + 0.5) / (prior_down.sum() + 1)
        breadth = float(current[current >= 0].mean())
        forecast = breadth * p_up_after_up + (1 - breadth) * p_up_after_down
        records.append((date, level, breadth, forecast))
    return pd.DataFrame(records, columns=("date_enc", "market_zero", "breadth_today", "transition")).set_index("date_enc")


def load_split(data, split, network, tower):
    columns = ["sample_id", "date_enc", "Stk_enc", *tower.DAILY, *tower.LAGS, "label"]
    raw = pq.read_table(data / f"{split}.parquet", columns=columns).to_pandas()
    snapshot = today_inputs(raw, tower.LAGS)
    raw = raw.merge(network, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
    if raw["sh_deg"].isna().any() or raw["sample_id"].duplicated().any():
        raise ValueError(f"{split}: unexpected network coverage or sample keys")
    frame = tower.add_row_features(raw).sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    return frame, tower.build_day_table(frame).join(snapshot, validate="one_to_one")


def market_levels(tower, table, fit_dates):
    return pd.concat([tower.rank_normal(table[col], fit_dates) for col in tower.DISPERSION], axis=1).mean(axis=1)


def dynamic_weights(table, market, fit_dates, eval_dates):
    market_mean = table.loc[fit_dates, "rate"].mean()
    channels = [np.sign(market.loc[eval_dates].to_numpy())]
    for col in ("market_zero", "transition"):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(table.loc[fit_dates, [col]], table.loc[fit_dates, "rate"])
        channels.append(np.sign(model.predict(table.loc[eval_dates, [col]]) - market_mean))
    agreement = (channels[0] != 0) & (channels[0] == channels[1]) & (channels[0] == channels[2])
    return pd.Series(np.where(agreement, BETA_AGREE, BETA_DISAGREE), index=eval_dates)


def fit_experts(tower, train, target, columns, days, fit_dates):
    breadth = days["breadth_today"]
    ref = np.sort(breadth.loc[fit_dates].to_numpy())
    train_is_strong = train["date_enc"].map(breadth).to_numpy() > np.median(ref)
    if min(train.loc[train_is_strong, "date_enc"].nunique(), train.loc[~train_is_strong, "date_enc"].nunique()) < 30:
        raise ValueError("A market expert has too few training dates")
    experts = [tower.fit_row_tower(train.loc[keep], columns, "ranker_shallow")
               for keep in (train_is_strong, ~train_is_strong)]
    strong, weak = [tower.within_day_z(target, tower.score_rows(models, target, columns, "ranker_shallow"))
                    for models in experts]
    target_breadth = target["date_enc"].map(breadth).to_numpy()
    share = np.searchsorted(ref, target_breadth, side="right") / len(ref)
    return share * strong + (1 - share) * weak


def stock_sensitivity(train, industry=None):
    target = train["label"].to_numpy(dtype=float)
    grouped = train.groupby("date_enc")["label"]
    # Use other stocks' realized market breadth as a training target covariate.
    # At prediction time only the day's forecast market level multiplies the fitted coefficient.
    x = (grouped.transform("sum").to_numpy() - target) / (grouped.transform("size").to_numpy() - 1)
    sufficient = pd.DataFrame({"stock": train["Stk_enc"].to_numpy(), "n": 1, "x": x, "y": target,
                               "xx": x * x, "xy": x * target}).groupby("stock").sum()
    xx = sufficient["xx"] - sufficient["x"] ** 2 / sufficient["n"]
    xy = sufficient["xy"] - sufficient["x"] * sufficient["y"] / sufficient["n"]
    prior = float(xy.sum() / xx.sum())
    penalty = SHRINK_DAYS * grouped.mean().var(ddof=0)
    stock_prior = prior
    if industry is not None:
        membership = industry.reindex(sufficient.index)
        within = pd.DataFrame({"xx": xx, "xy": xy}).groupby(membership).sum()
        industry_prior = (within["xy"] + penalty * prior) / (within["xx"] + penalty)
        stock_prior = membership.map(industry_prior).fillna(prior)
    coefficient = (xy + penalty * stock_prior) / (xx + penalty)
    return ((coefficient - prior) / max(float(coefficient.std(ddof=0)), 1e-8)).clip(-2, 2)


def industry_snapshots(data, dates):
    parquet = pq.ParquetFile(data / "Relation.parquet")
    date_column = parquet.schema_arrow.names.index("date_enc")
    mapping = {}
    needed = set(dates)
    for index in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(index).column(date_column).statistics
        if stats and stats.min == stats.max and stats.min in needed:
            if stats.min in mapping:
                raise ValueError("Industry date appears in multiple row groups")
            mapping[stats.min] = index
    if set(mapping) != needed:
        raise ValueError("Industry snapshot date coverage is incomplete")
    result = {}
    for date in dates:
        table = parquet.read_row_group(mapping[date], columns=["date_enc", "Stk_enc1", "Stk_enc2", "relation"])
        table = table.filter(pc.equal(table["relation"], "industry"))
        left, right = (table[column].to_numpy() for column in ("Stk_enc1", "Stk_enc2"))
        if not np.all(table["date_enc"].to_numpy() == date):
            raise ValueError("Industry snapshot includes an unexpected date")
        nodes = np.union1d(left, right)
        groups = np.arange(int(nodes.max()) + 1)
        np.minimum.at(groups, left, right)
        np.minimum.at(groups, right, left)
        if not np.array_equal(groups[left], groups[right]):
            raise ValueError("Industry edges do not define disjoint groups")
        result[date] = pd.Series(groups[nodes], index=nodes)
    return result


def score_auc(dates, labels, score):
    if not np.isfinite(score).all():
        raise ValueError("Non-finite score")
    pools = [roc_auc_score(labels[keep], score[keep]) for shift in range(PHASES)
             if (keep := (dates - dates.min()) % PHASES == shift).any()]
    ps, ns = np.sort(score[labels == 1]), np.sort(score[labels == 0])
    dates_present, day = np.unique(dates, return_inverse=True)
    group_count = len(dates_present)
    positive = labels == 1
    win_p = (np.searchsorted(ns, score[positive], side="left") +
             np.searchsorted(ns, score[positive], side="right")) / 2
    win_n = len(ps) - (np.searchsorted(ps, score[~positive], side="left") +
                       np.searchsorted(ps, score[~positive], side="right")) / 2
    pos = np.bincount(day[positive], minlength=group_count)
    neg = np.bincount(day[~positive], minlength=group_count)
    by_date = pd.Series(dates).groupby(day, sort=True).indices
    daily = np.array([roc_auc_score(labels[idx], score[idx]) for idx in by_date.values()])
    wins = win_p.sum()
    pooled = float(wins / (len(ps) * len(ns)))
    dropped = (wins - np.bincount(day[positive], weights=win_p, minlength=group_count)
               - np.bincount(day[~positive], weights=win_n, minlength=group_count) + daily * pos * neg)
    dropped /= (len(ps) - pos) * (len(ns) - neg)
    np.testing.assert_allclose(pooled, roc_auc_score(labels, score), atol=1e-12, rtol=0)
    for checked in (0, group_count - 1):
        keep = day != checked
        np.testing.assert_allclose(dropped[checked], roc_auc_score(labels[keep], score[keep]), atol=1e-12, rtol=0)
    return {"pooled_auc": pooled, "daily_auc": float(daily.mean()),
            "sparse_pooled_auc": float(np.mean(pools)),
            "drop_one_day_auc": dict(zip(map(str, dates_present), dropped.tolist(), strict=True))}


def summarize(rolling):
    baseline = [values["fixed"] for values in rolling.values()]
    baseline_sparse = np.array([item["sparse_pooled_auc"] for item in baseline])
    summary = {}
    for model in next(iter(rolling.values())):
        stats = [values[model] for values in rolling.values()]
        dense = np.array([item["pooled_auc"] for item in stats])
        sparse = np.array([item["sparse_pooled_auc"] for item in stats])
        diff = np.concatenate([np.array(list(x["drop_one_day_auc"].values())) -
                               np.array(list(y["drop_one_day_auc"].values()))
                               for x, y in zip(stats, baseline, strict=True)])
        summary[model] = {"rolling_pooled_auc": float(dense.mean()), "worst_fold_pooled_auc": float(dense.min()),
                          "rolling_daily_auc": float(np.mean([item["daily_auc"] for item in stats])),
                          "rolling_sparse_auc": float(sparse.mean()), "worst_sparse_fold_auc": float(sparse.min()),
                          "positive_sparse_folds": int((sparse > baseline_sparse).sum()),
                          "drop_one_day_gain_fraction": float((diff > 0).mean()),
                          "drop_one_day_min_delta": float(diff.min()), "drop_one_day_max_delta": float(diff.max())}
    ref = summary["fixed"]
    tested = (set(VARIANTS) - {"fixed"}) | {"sensitivity_industry"}
    eligible = [name for name, metrics in summary.items() if name in tested
                and metrics["rolling_pooled_auc"] > ref["rolling_pooled_auc"]
                and metrics["rolling_sparse_auc"] > ref["rolling_sparse_auc"]
                and metrics["worst_sparse_fold_auc"] >= ref["worst_sparse_fold_auc"]
                and metrics["positive_sparse_folds"] >= 2
                and metrics["drop_one_day_gain_fraction"] >= 0.8]
    selection = max(eligible, key=lambda name: summary[name]["rolling_sparse_auc"]) if eligible else "fixed"
    return summary, eligible, selection


def run(data, tower_source, output, reference):
    tower = module_at(tower_source)
    network = pq.read_table(data / "Features" / "network_features.parquet",
                            columns=["date_enc", "Stk_enc", *tower.NET]).to_pandas()
    train, train_days = load_split(data, "Train", network, tower)
    val, val_days = load_split(data, "Validation", network, tower)
    table = pd.concat([train_days, val_days], verify_integrity=True)
    del network
    cols = tower.row_feature_list(train)
    expected = json.loads(reference.read_text(encoding="utf-8")) if reference is not None else None
    results, regimes = {}, {}
    for first, last in (*tower.ROLLING_FOLDS, tower.OFFICIAL_FOLD):
        official = first == tower.OFFICIAL_FOLD[0]
        if official:
            summary, eligible, selected = summarize(results)
            print(f"Locked from training folds: {selected} (eligible: {eligible})", flush=True)
        period = "official" if official else f"{first}-{last}"
        fit = train.loc[train["date_enc"].le(first - 2)]
        reference_days = train_days.index[train_days.index <= first - 2]
        target = val if official else train.loc[train["date_enc"].between(first, last)]
        dates = target["date_enc"]
        eval_dates = pd.Index(np.sort(dates.unique()))
        y = target["label"].to_numpy()
        day = market_levels(tower, table, reference_days)
        m = dates.map(day).to_numpy()
        print(f"{period}: train until {first - 2}; fit shared and two market rankers", flush=True)
        models = tower.fit_row_tower(fit, cols, "ranker_shallow")
        stock = tower.within_day_z(target, tower.score_rows(models, target, cols, "ranker_shallow"))
        e = fit_experts(tower, fit, target, cols, table, reference_days)
        expert_stock = (1 - EXPERT_WEIGHT) * stock + EXPERT_WEIGHT * e
        sensitivity = np.tanh(m) * target["Stk_enc"].map(stock_sensitivity(fit)).fillna(0).to_numpy()
        all_beta = dynamic_weights(table, day, reference_days, reference_days.append(eval_dates))
        beta_by_day = all_beta.loc[eval_dates]
        beta = dates.map(beta_by_day).to_numpy()
        constant_beta = float(all_beta.loc[reference_days].mean())
        regimes[period] = {"low_stock_weight_days": int(beta_by_day.eq(BETA_AGREE).sum()),
                           "evaluated_days": len(eval_dates), "mean_beta": float(beta_by_day.mean()),
                           "constant_beta_from_training": constant_beta}
        result = {}
        for name, variant in VARIANTS.items():
            s = expert_stock if "experts" in variant else stock
            if "sensitivity" in variant:
                s = s + SENSITIVITY_WEIGHT * sensitivity
            if "experts" in variant or "sensitivity" in variant:
                s = tower.within_day_z(target, s)
            weight = beta if "dynamic" in variant else BETA
            result[name] = score_auc(dates.to_numpy(), y, expit(m + weight * s))
        result["market_only"] = score_auc(dates.to_numpy(), y, expit(m))
        result["constant_mean_beta"] = score_auc(dates.to_numpy(), y, expit(m + constant_beta * stock))
        if expected is not None:
            checked = expected["periods"][period]["dispersion_only"]
            for key in ("pooled_auc", "daily_auc"):
                np.testing.assert_allclose(result["fixed"][key], checked[key], atol=1e-12, rtol=0)
            np.testing.assert_allclose(result["fixed"]["sparse_pooled_auc"],
                                       checked["sparse_pooled_auc_offset_mean"], atol=1e-12, rtol=0)
        results[period] = result
        print(pd.DataFrame(result).T[["pooled_auc", "daily_auc", "sparse_pooled_auc"]].to_string(), flush=True)
    payload = {"periods": results, "regimes": regimes, "rolling_summary": summary, "eligible": eligible,
               "selection": selected, "settings": {
                   "baseline_beta": BETA, "agreement_beta": BETA_AGREE, "disagreement_beta": BETA_DISAGREE,
                   "expert_fraction": EXPERT_WEIGHT, "sensitivity_fraction": SENSITIVITY_WEIGHT,
                   "stock_beta_shrinkage_equivalent_dates": SHRINK_DAYS, "sparse_interval": PHASES,
                   "gate": "Keep or increase pooled and worst sparse AUC; improve mean sparse AUC "
                           "and at least two sparse folds; >=80% positive leave-one-date deltas; "
                           "maximum sparse AUC among eligible variants.",
                   "official_diagnostic": True, "fitting_max_date": "first evaluation code - 2",
                   "baseline_reproduced": reference is not None}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_industry_check(data, tower_source, output):
    payload = json.loads(output.read_text(encoding="utf-8"))
    tower = module_at(tower_source)
    folds = (*tower.ROLLING_FOLDS, tower.OFFICIAL_FOLD)
    industries = industry_snapshots(data, [first - 2 for first, _ in folds])
    network = pq.read_table(data / "Features" / "network_features.parquet",
                            columns=["date_enc", "Stk_enc", *tower.NET]).to_pandas()
    train, train_days = load_split(data, "Train", network, tower)
    val, val_days = load_split(data, "Validation", network, tower)
    table = pd.concat([train_days, val_days], verify_integrity=True)
    del network
    cols = tower.row_feature_list(train)
    results = payload["periods"]
    for first, last in folds:
        official = first == tower.OFFICIAL_FOLD[0]
        period = "official" if official else f"{first}-{last}"
        if official:
            rolling = {key: value for key, value in results.items() if key != "official"}
            payload["rolling_summary"], payload["eligible"], payload["selection"] = summarize(rolling)
        fit = train.loc[train["date_enc"].le(first - 2)]
        target = val if official else train.loc[train["date_enc"].between(first, last)]
        fit_dates = train_days.index[train_days.index <= first - 2]
        m = target["date_enc"].map(market_levels(tower, table, fit_dates)).to_numpy()
        dates = target["date_enc"].to_numpy()
        labels = target["label"].to_numpy()
        models = tower.fit_row_tower(fit, cols, "ranker_shallow")
        rank = tower.within_day_z(target, tower.score_rows(models, target, cols, "ranker_shallow"))
        expected = results[period]["fixed"]["pooled_auc"]
        np.testing.assert_allclose(roc_auc_score(labels, expit(m + BETA * rank)), expected, atol=1e-12, rtol=0)
        industry = industries[first - 2]
        sensitivity = target["Stk_enc"].map(stock_sensitivity(fit, industry)).fillna(0).to_numpy()
        stock = tower.within_day_z(target, rank + SENSITIVITY_WEIGHT * np.tanh(m) * sensitivity)
        current = score_auc(dates, labels, expit(m + BETA * stock))
        results[period]["sensitivity_industry"] = current
        coverage = float(fit["Stk_enc"].isin(industry.index).mean())
        payload["regimes"][period]["industry_coverage_in_training"] = coverage
        print(f"{period} industry sensitivity: pooled={current['pooled_auc']:.6f}, "
              f"daily={current['daily_auc']:.6f}, sparse={current['sparse_pooled_auc']:.6f}, "
              f"industry coverage={coverage:.3f}", flush=True)
    payload["settings"]["industry_sensitivity"] = (
        "Latest eligible training-date industry graph; stock coefficients shrink toward an industry slope "
        "and unclassified stocks toward the pooled market slope.")
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tower-source", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--industry-check", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("market_stock_interactions_auc.json"))
    cli = parser.parse_args()
    if cli.industry_check:
        run_industry_check(cli.data.resolve(), cli.tower_source.resolve(), cli.output)
    else:
        run(cli.data.resolve(), cli.tower_source.resolve(), cli.output, cli.reference)
