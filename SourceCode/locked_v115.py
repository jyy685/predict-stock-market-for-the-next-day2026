"""One locked evaluation on Validation. No tuning and no test data."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from alarms_v114 import predict,measure
from snapshot_v109 import inputs
from extreme_v108 import flags,labels,pair_auc,evaluate
OUT=Path("Results/V115")


def run():
    train=labels()
    ref=pd.read_csv("Results/V109/features.csv",index_col=0)
    tr=train.index[(train.index<=248)&(flags(train.b)==0)]
    features=inputs("Validation")
    features.to_csv(OUT/"features.csv")
    current=pd.read_parquet("Validation.parquet",columns=["date_enc","up_lag0"])
    b=current[current.up_lag0>=0].groupby("date_enc").up_lag0.mean()
    te=b.index[flags(b)==0]
    f=pd.concat([ref,features])
    forecasts=[]
    for name in ("joint","two"):
        g=predict(f,tr,te,name)
        for t in te:
            single=predict(f.loc[list(tr)+[t]],tr,pd.Index([t]),name)
            np.testing.assert_allclose(g.loc[t,["risk","direction","score"]].to_numpy(float),
                                       single.iloc[0][["risk","direction","score"]].to_numpy(float),atol=1e-12,rtol=0)
        forecasts.append(g)
    frame=pd.concat(forecasts)
    frame.to_csv(OUT/"locked.csv")
    x=labels("Validation")
    assert x.b.equals(b) and len(x)==25
    target=pd.read_parquet("Validation.parquet",columns=["date_enc","label"])
    rows=[]
    for name,g in frame.groupby("name"):
        s=g.score.reindex(x.index,fill_value=0)
        metric=pair_auc(x,s.to_numpy())
        assert abs(metric-roc_auc_score(target.label,target.date_enc.map(s)))<1e-12
        loo=[pair_auc(x.drop(t),s.drop(t).to_numpy()) for t in x.index]
        rows.append(dict(name=name,**measure(g,x.loc[g.index]),full=metric,worst=min(loo),best=max(loo)))
    dates=x[["b","y"]].join(frame[frame.name=="joint"][["risk","direction","alert","bull","score"]])
    dates["eligible"]=dates.index.isin(te)
    dates["extreme"]=flags(x.y)
    dates.to_csv(OUT/"dates.csv")
    print(dates.round(4).to_string())
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"summary.csv",index=False)
    print(r.round(5).to_string(index=False))
    a=evaluate(x.loc[te],f.loc[te,"industry_lag"],f.loc[te,"mean4"])
    pd.DataFrame([a]).to_csv(OUT/"audit.csv",index=False)
    print(a)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
