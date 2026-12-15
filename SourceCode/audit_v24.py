"""V24 result integrity and score-scale checks. No refitting or extra model selection."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import pair_market_v24 as pm
import review_v24 as review


def audit():
    root = review.OUT
    metadata = json.loads(review.RECORD.read_text(encoding="utf-8"))
    assert metadata["validation"]
    for key, path in [("design", root/"protocol.md"), ("model", pm.__file__), ("review", review.__file__)]:
        assert metadata["sha256"][key] == review.sha(path)
    assert metadata["train_digest"] == review.sha(root/"train.csv")
    for key, expected in metadata["train_tables"].items():
        assert expected == review.sha(review.CACHE/("train_"+key+".csv"))
    f = pd.read_csv(root/"folds.csv")
    daily = pd.read_csv(root/"daily.csv")
    groups = pd.read_csv(root/"groups.csv")
    summary = pd.read_csv(root/"summary.csv").set_index("model")
    fits = pd.read_csv(root/"fits.csv")
    train = pd.read_csv(root/"train.csv").set_index("model")
    assert not f.duplicated(["period", "model"]).any()
    assert not daily.duplicated(["period", "date_enc"]).any()
    assert (f.trained_until==f.origin-2).all()
    assert (fits.end==fits.origin-2).all() and (fits.start==pm.EARLY).all()
    assert (fits.n_days==fits.end-fits.start+1).all()
    assert (f.gain_daily==0).all()
    np.testing.assert_allclose(summary[train.columns].select_dtypes("number"),
                               train.select_dtypes("number"), rtol=0, atol=2e-10)
    assert summary.train_pass.equals(train.train_pass)
    patterns = []
    for key, (origin, first, last) in {**review.TRAIN, **review.VALIDATION}.items():
        b = daily[daily.period==key]
        np.testing.assert_array_equal(b.date_enc, np.arange(first, last+1))
        candidate = f[f.period==key].set_index("model")
        assert len(candidate)==len(summary)
        gap = np.abs(np.subtract.outer(b.date_enc.to_numpy(), b.date_enc.to_numpy()))
        wide = np.triu(gap>=12)
        fixed = np.triu((gap>0)&(gap%12==0))
        assert not np.any(fixed & ~wide)
        np.testing.assert_allclose(b.stock_cost, -b.reverse, rtol=0, atol=1e-10)
        g = groups[groups.period==key]
        for model, data in g.groupby("model"):
            rows = data.set_index("group")
            target = candidate.loc[model]
            for name, count in [("far", wide.sum()), ("short", (gap>0).sum()//2-wide.sum())]:
                assert rows.loc[name, "date_pairs"] == count
                subs = data[data.group.str.startswith(name+"_")]
                assert subs.date_pairs.sum()==count
                assert subs.stock_pairs.sum()==rows.loc[name, "stock_pairs"]
                value = np.average(subs.auc, weights=subs.stock_pairs)
                np.testing.assert_allclose(value, target[name], rtol=0, atol=2e-10)
            mix = rows.loc[["short", "far"]]
            np.testing.assert_allclose(np.average(mix.auc, weights=mix.stock_pairs),
                                       target.cross, rtol=0, atol=2e-10)
        diagnostics = fits[(fits.origin==origin)&(fits.model=="stock_cost")].iloc[0]
        patterns.append(dict(period=key, days=len(b), early_oof_days=diagnostics.n_days,
                             train_margin_sd=diagnostics.level_sd, forecast_margin_sd=b.V21.std(ddof=0),
                             shift_correlation=b.day_cost.corr(b.stock_cost),
                             avg_abs_shift_difference=abs(b.day_cost-b.stock_cost).mean(),
                             all_date_pairs=(gap>0).sum()//2, far_date_pairs=wide.sum(),
                             fixed12_date_pairs=fixed.sum()))
    output = pd.DataFrame(patterns)
    dm.save_csv(output, "scale_checks.csv", root)
    print(output.round(6).to_string(index=False))
    print("Verified chronology, training lock, all pair counts and grouped AUC identities.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        audit()
