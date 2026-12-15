"""Read-only checks on saved V20 results and paired uncertainty by market call."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import neutral_v20 as n
import review_v20 as rv


def run():
    record = json.loads(rv.RECORD.read_text(encoding="utf-8"))
    assert record["validation"] and record["train_digest"] == rv.digest(rv.OUT/"train.csv")
    assert record["sha256"]["protocol"] == rv.digest(rv.OUT/"protocol.md")
    assert record["sha256"]["model"] == rv.digest(n.__file__)
    assert record["sha256"]["evaluator"] == rv.digest(rv.__file__)
    detail = pd.read_csv(rv.OUT/"daily.csv")
    folds = pd.read_csv(rv.OUT/"folds.csv")
    summary = pd.read_csv(rv.OUT/"summary.csv").set_index("model")
    fits = pd.read_csv(rv.OUT/"fits.csv")
    assert fits.loc[fits.model.isin(["neutral", "stable"]), "max_cov"].max() < 1e-8
    assert (fits.train_last == fits.origin-2).all()
    np.testing.assert_allclose(folds.both_hit+folds.one_miss+folds.both_miss,
                               folds.gain_pooled, rtol=0, atol=3e-10)
    assert not detail.duplicated(["period", "date_enc", "model"]).any()
    assert len(folds) == len(summary)*(len(rv.TRAIN)+1)
    records = []
    for scope, periods in [("rolling", rv.PRIMARY), ("frozen", ["frozen"]),
                           ("shifts", rv.SHIFT), ("validation", ["validation"])]:
        sample = detail[detail.period.isin(periods)]
        days = sample[sample.model==rv.BENCHMARK].set_index("date_enc").sort_index()
        assert days.index.is_unique
        freq = []
        for key in periods:
            ix = days.index[days.period==key]
            freq.append(dm.bootstrap_counts(len(ix), n.SEED+int(ix.min())+len(ix)))
        draws = np.hstack(freq)
        for model, frame in sample.groupby("model", sort=False):
            frame = frame.set_index("date_enc").sort_index()
            np.testing.assert_array_equal(frame.index, days.index)
            np.testing.assert_allclose(frame.daily-days.daily, frame.gain, rtol=0, atol=2e-10)
            np.testing.assert_array_equal(frame.miss, days.miss)
            np.testing.assert_array_equal(frame.miss, (frame.market>0)!=(frame.rate>0.5))
            if scope == "rolling":
                for field in ["pooled", "daily", "sparse12"]:
                    block = folds[(folds.model==model)&folds.period.isin(rv.PRIMARY)]
                    np.testing.assert_allclose(block[field].mean(), summary.loc[model, field],
                                               rtol=0, atol=2e-10)
            miss = frame.miss.to_numpy()
            for name, mask in [("miss", miss), ("hit", ~miss),
                               ("extreme_miss", miss & frame.extreme.to_numpy())]:
                values = frame.gain.to_numpy()[mask]
                selected = draws[:, mask]
                counts = selected.sum(1)
                valid = counts > 0
                deltas = (selected[valid] @ values) / counts[valid]
                loo = (values.sum()-values)/(len(values)-1)
                records.append(dict(scope=scope, model=model, subset=name, n=len(values),
                                    mean=values.mean(), low=np.quantile(deltas, 0.025),
                                    high=np.quantile(deltas, 0.975), valid=valid.sum(),
                                    skipped=(~valid).sum(), loo_low=loo.min(), loo_high=loo.max()))
    result = pd.DataFrame(records)
    dm.save_csv(result, "conditional_uncertainty.csv", rv.OUT)
    print(result[result.model.isin(n.CANDIDATES) & (result.subset=="miss")].to_string(index=False))
    print("Verified locked design, date coverage, aggregates and pooled pair contributions.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
