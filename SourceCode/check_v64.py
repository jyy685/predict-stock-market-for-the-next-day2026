"""Additional audit, decided after V64. No five-day window may touch its profile."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from recover_v64 import ROOT, X, PRIMARY, save, second, counts

def run():
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","label"])
    a=raw.groupby("date_enc").label.agg(["mean","size","sum"])
    hist=pd.read_csv(ROOT/"history.csv").set_index("date_enc")
    series=pd.read_csv(ROOT/"predictions.csv",dtype=dict(period=str))
    rows=[]
    fields=[*X,"relay"]
    for tag in PRIMARY:
        start=int(tag)
        sample=series[series.period==tag].set_index("date_enc")
        tr=hist.loc[25:start-2]
        tr=tr[tr.index-4>tr.profile_end]
        q=sample[sample.index-4>sample.profile_end]
        assert len(q)==47
        q=q.assign(relay=q.raw_relay)
        outputs,_=second(tr[fields],q[fields],a.loc[tr.index,"mean"],signals=["relay"])
        y=raw[raw.date_enc.isin(q.index)]
        obs=a.loc[q.index]
        den=np.outer(obs["sum"].to_numpy(float),(obs["size"]-obs["sum"]).to_numpy(float))
        scores={}
        for key in ["raw_relay","learn_relay","plus_relay","breadth_controls"]:
            s=outputs[key]
            direct=roc_auc_score(y.label,y.date_enc.map(pd.Series(s,index=q.index)))
            np.testing.assert_allclose(direct,counts(s,den).sum()/den.sum(),atol=1e-11)
            scores[key]=direct
        rows.append(dict(period=tag,nfit=len(tr),nquery=len(q),**scores,delta=scores["plus_relay"]-scores["breadth_controls"]))
    save(rows,"disjoint")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(rows).mean(numeric_only=True))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

