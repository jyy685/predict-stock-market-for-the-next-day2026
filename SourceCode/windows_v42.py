"""Retrospective comparison using only the Train and Validation input panels."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from snapshots_v42 import OUT


def window_summary(a):
    return dict(first=int(a.date_enc.min()),last=int(a.date_enc.max()),daily=a.auc.mean(),
                days_positive=int((a.auc>.5).sum()),median=a.auc.median(),
                trimmed=a.auc.sort_values().iloc[1:-1].mean(),
                breadth_link=a.today.corr(a.rate),rank_lag=a.auc_lag.mean())


def run():
    rows = []
    for name in ("Train","Validation"):
        df = pd.read_parquet(name+".parquet",columns=["date_enc","feature013","up_lag0","label"])
        for day,g in df.groupby("date_enc"):
            ok = g.up_lag0>=0
            x = g.feature013.to_numpy(float)
            y = g.label.to_numpy()
            rows.append(dict(date_enc=day,auc=roc_auc_score(y,x),clipped=roc_auc_score(y,x.clip(-6,6)),
                             auc_lag=roc_auc_score(y[ok],g.up_lag0.to_numpy()[ok]),
                             today=g.loc[ok,"up_lag0"].mean(),rate=y.mean()))
    days = pd.DataFrame(rows)
    np.testing.assert_array_equal(days.date_enc,np.arange(275))
    scored = pd.read_csv(OUT/"regime_daily.csv")
    scored = scored[scored.period!="frozen"]
    np.testing.assert_allclose(scored.today_return,days.clipped.iloc[100:],rtol=0,atol=1e-9)
    hist = pd.DataFrame([window_summary(days.iloc[i:i+25]) for i in range(226)])
    actual = pd.DataFrame([window_summary(days.iloc[250:])])
    print(hist.describe().round(6).to_string())
    print(actual.to_string(index=False))
    print("train rolling 100-249",days.auc.iloc[100:250].mean())
    print("validation beyond", (hist>=actual.iloc[0]).sum().to_dict())
    print("max",hist.loc[hist.daily.idxmax()].to_dict())
    days.to_csv(OUT/"continuation_daily.csv",index=False,float_format="%.10g",lineterminator="\n")
    pd.concat([hist,actual],ignore_index=True).to_csv(OUT/"windows.csv",index=False,
                                                         float_format="%.10g",lineterminator="\n")


if __name__=="__main__":
    run()
