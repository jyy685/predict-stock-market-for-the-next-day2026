"""Locked train stress tests and a single validation run. No test code."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from lags_v103 import inputs
from mix_v102 import snapshot
from event_v96 import HIST, read, panel
from peers_v94 import val_cache, validation_sector
from retrieval_v65 import metrics
from stress_v14 import sample_dates
from levels_v78 import batch

OUT=Path("Results/V104")
MODELS=["mean4","one"]


def predictions(split):
    data=panel(split)
    if split=="Train":
        ind=np.load(HIST/"industry.npy")
    else:
        assert split=="Validation"
        rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    rows=[]
    for t,g in data.groupby("date_enc"):
        if split=="Train":
            group,z=ind[t],read(t)
        else:
            group,z=validation_sector(rel,t),val_cache(rel,g,t)
        score=inputs(g,z,group,0,0)[0]
        if split=="Validation" or t<75:
            alt=snapshot(g,z,group)
            np.testing.assert_allclose(score,[alt["edges_within"+str(k)] for k in range(1,5)],atol=1e-12,rtol=0)
        rows.append(dict(date_enc=t,mean4=score.mean(),one=score[0]))
    d=pd.DataFrame(rows).set_index("date_enc")
    if split=="Train":
        check=pd.read_csv("Results/V103/daily.csv").drop_duplicates("date_enc").set_index("date_enc")
        np.testing.assert_allclose(d.loc[check.index,MODELS],check[["main","yesterday"]],atol=1e-12,rtol=0)
    d.to_csv(OUT/(split+"_scores.csv"))
    target=pd.read_parquet(split+".parquet",columns=["date_enc","label"])
    y=target.groupby("date_enc").label.agg(["sum","size"])
    for name in MODELS:
        expected=roc_auc_score(target.label,target.date_enc.map(d[name]))
        assert abs(expected-metrics(d[name].to_numpy(),y["sum"].to_numpy(),y["size"].to_numpy())["auc"])<1e-12
    return d.join(y)


def evaluate(tag,d,cut):
    rows=[]
    p,n=d[["sum","size"]].to_numpy().T
    for k in MODELS:
        s=d[k].to_numpy()
        y=p/n
        result=metrics(s,p,n)
        loo=[]
        for i in range(len(d)):
            idx=np.arange(len(d))!=i
            loo.append(metrics(s[idx],p[idx],n[idx])["auc"])
        rows.append(dict(period=tag,name=k,**result,min_leave=min(loo),max_leave=max(loo),
                     rho=spearmanr(s,y).statistic,correct=int(((s>cut[k])==(y>.5)).sum()),days=len(d),
                     majority=int((y>.5).sum()),call=int((s>cut[k]).sum()),cut=cut[k]))
    return rows


def run():
    train=predictions("Train")
    cut=train.loc[:48,MODELS].median()
    subj=train.loc[50:249]
    results=evaluate("train200",subj,cut)
    for a in range(50,250,25):
        results+=evaluate(str(a),subj.loc[a:a+24],cut)
    rng=np.random.default_rng(1041216)
    ids=sample_dates(rng,200,16,5000,5)[0]
    p,n=subj[["sum","size"]].to_numpy().T
    scores={k:batch(subj[k].to_numpy()[ids],p[ids],n[ids]) for k in MODELS}
    sparse=pd.DataFrame(scores).describe(percentiles=[.05,.5,.95]).T
    sparse.to_csv(OUT/"sparse.csv")
    print(sparse.round(6).to_string(),flush=True)
    val=predictions("Validation")
    results+=evaluate("validation",val,cut)
    s=pd.DataFrame(results)
    s.to_csv(OUT/"summary.csv",index=False)
    print(s.round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
