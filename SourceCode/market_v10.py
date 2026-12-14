"""Compare V10 daily corrections on identical V8-B scores. Run from repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import candle_range as candle
import industry_v9 as v9
import market_evaluation as ev
import market_v5 as v5
import range_signals as rs
import regime_v6 as v6
import snapshot_features as sf
import v10_baselines as roots
import width_bank as wb
import offset_windows as ow
from v10_baselines import B, CACHE, OUTPUT

RECORD = Path("experiments/market_v10.json")
CONTROLS = ("guard_only", "guard_combined", B, "industry_joint")
NAMES = (*rs.NAMES, *wb.NAMES)
FOLLOW_UP = ("candle_location", "candle_wick", "smooth_return", "range_smooth",
             "turn_width", *wb.GUARDED)


def features():
    raw = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:274]
    extra = candle.features(["Train", "Validation"])
    np.testing.assert_array_equal(raw.index, extra.index)
    return raw.join(extra.drop(columns="usable")).join(wb.features(["Train", "Validation"])), extra


def read_frame(origin):
    frame = pd.read_parquet(CACHE / f"baseline_{origin}.parquet")
    assert frame.sample_id.is_unique and frame.date_enc.is_monotonic_increasing
    assert frame.date_enc.min() == origin and frame.date_enc.max() == roots.ORIGINS[origin]
    return frame


def adjustments(train, future):
    price = rs.adjust(train, future)
    return price.join(wb.adjust(train, future, price))


def score(day, frame, origin, names=NAMES):
    end = int(frame.date_enc.max())
    changes = adjustments(day.loc[:origin - 2], day.loc[origin:end].drop(columns=v6.OUTCOMES))
    scores = {k: frame[k].to_numpy() for k in CONTROLS}
    for name in names:
        scores[name] = scores[B] + frame.date_enc.map(changes[name]).to_numpy()
    return scores


def select(development):
    """Lock one candidate per hypothesis on training dates 100-199."""
    if tuple(development) != ("100", "150"):
        raise ValueError("Expected two development folds")
    utility = {}
    for name in (B, *NAMES):
        folds = [d[name] for d in development.values()]
        sparse = [f["sparse12"] for f in folds]
        gaps = [f[f"sparse{h}"] for f in folds for h in (6, 9, 12)]
        utility[name] = .40 * min(sparse) + .20 * np.mean(sparse) + .2 * np.mean(gaps) + .2 * np.mean(
            [f["pooled"] for f in folds])
    return {family: max(tags, key=utility.get) for family, tags in
            [("geometry", rs.CANDLES), ("dispersion", rs.TAIL), ("combined", rs.COMBOS),
             ("widths", wb.WIDTHS), ("hybrid", wb.HYBRID)]}, utility


def stress(day, names):
    frame = read_frame(50)
    preds = score(day, frame, 50, names)
    result = v9.schedule_scores(frame, preds)
    old = json.loads(v9.RECORD.read_text(encoding="utf-8"))["paired_18"]
    for key in CONTROLS:
        np.testing.assert_allclose(result[key].mean(), old[key]["mean"], atol=1e-10, rtol=0)
    records = []
    for key, values in result.items():
        diff = values - result[B]
        records.append(dict(model=key, mean=values.mean(), delta=diff.mean(), median_delta=np.median(diff),
                            q05_delta=np.quantile(diff, .05), q95_delta=np.quantile(diff, .95),
                            beat_B=(diff > 0).mean(), gain_00660=(diff >= v9.GAP).mean(),
                            auc_ge_065=(values >= .65).mean()))
    return pd.DataFrame(records).set_index("model")


def recheck(day, names):
    if not all((CACHE / f"offset_{k}.parquet").exists() for k in ow.ALTERNATE):
        ow.build()
    records = []
    for k in ow.ALTERNATE:
        frame = pd.read_parquet(CACHE / f"offset_{k}.parquet")
        y, dates = frame.label.to_numpy(), frame.date_enc.to_numpy()
        assert dates.min() == k and dates.max() == k + 49
        shifts = adjustments(day.loc[:k - 2], day.loc[k:k + 49].drop(columns=v6.OUTCOMES))
        for name in (B, *names):
            score = frame[B].to_numpy()
            if name != B:
                score = score + frame.date_enc.map(shifts[name]).to_numpy()
            stat = ev.block_metrics(y, dates, score)[0]
            records.append(dict(origin=k, model=name, **stat))
    table = pd.DataFrame(records)
    table.to_csv(OUTPUT / "offsets.csv", index=False, float_format="%.9f", lineterminator="\n")
    return table.groupby("model")[["pooled", "sparse12", "large_gap_loss"]].mean().to_dict("index")


def evaluate():
    roots.retrospective()
    day, extra = features()
    folds, sims, groups, paired, oof, labels = {}, {}, [], {}, {}, {}
    archive = json.loads(v9.RECORD.read_text(encoding="utf-8"))["summary"]
    frozen = None
    for key, start, stop in sorted(v5.FOLDS, key=lambda x: x[0] == "frozen"):
        print("Measuring", key, flush=True)
        if key == "frozen":
            frame, predictions = frozen
        else:
            frame = read_frame(start)
            predictions = score(day, frame, start)
        if start == 100:
            later = frame.date_enc.to_numpy() >= 150
            frozen = frame[later], {k: v[later] for k, v in predictions.items()}
            frame = frame[~later]
            predictions = {k: v[~later] for k, v in predictions.items()}
        stats, draws, grouped = v6.measure(day.loc[start:stop], frame, predictions, start + stop)
        folds[key], sims[key] = stats, draws
        groups.extend(dict(fold=key, **r) for r in grouped)
        if key != "frozen":
            d = draws["guard_combined"]
            paired[key] = {k: d[k] - d[B] for k in predictions}
            oof[key] = predictions
            labels[key] = frame.label.to_numpy()
        if key == "150":
            picks, utility = select(folds)
            print("Locked", picks, flush=True)
    summary = v6.summarize(folds, sims, pd.DataFrame(groups), output_dir=OUTPUT)
    for control in CONTROLS:
        for k in summary[control]:
            np.testing.assert_allclose(summary[control][k], archive[control][k], rtol=0, atol=1e-10)
    for name, row in summary.items():
        sample = np.mean([paired[str(k)][name] for k in ev.ORIGINS], axis=0)
        row["lo_vs_B"], row["hi_vs_B"] = np.quantile(sample, [.025, .975])
        row["third"] = folds["200"][name]["pooled"]
        row["third_sparse"] = folds["200"][name]["sparse12"]
        row["wins_vs_B"] = sum(int(folds[str(k)][name]["pooled"] > folds[str(k)][B]["pooled"]) for k in ev.ORIGINS)
        row["development"] = utility.get(name)
    summary_table = pd.DataFrame(summary).T.rename_axis("model")
    summary_table.to_csv(OUTPUT / "metrics.csv", float_format="%.9f", lineterminator="\n")
    print(summary_table.loc[[B, *picks.values()], ["rolling", "sparse", "worst_sparse", "third", "frozen", "val_pooled"]], flush=True)
    checks = v6.decision(summary, candidates=NAMES)
    review = tuple(dict.fromkeys([*picks.values(), *FOLLOW_UP]))
    offset = recheck(day, review)
    diagnostic = stress(day, review)
    diagnostic.to_csv(OUTPUT / "stress.csv", float_format="%.9f", lineterminator="\n")
    print(diagnostic.round(6).to_string(), flush=True)
    audit = dict(dates=len(extra), valid=int(extra.usable.sum()), invalid=int(extra.invalid_count.sum()),
                 min_high=int(extra.high_matches.min()), min_low=int(extra.low_matches.min()))
    cal = {name: v5.estimate_calibration(oof, labels, name) for name in review}
    records = dict(picks=picks, follow_up=FOLLOW_UP, controls=CONTROLS, audit=audit,
                   v6_checks=checks, offset=offset, calibration=cal,
                   stress=diagnostic.to_dict("index"), summary=summary, folds=folds)
    v5.save_json(RECORD, records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild or not all((CACHE / f"baseline_{k}.parquet").exists() for k in roots.ORIGINS):
        roots.build()
    if args.rebuild:
        ow.build()
    evaluate()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
