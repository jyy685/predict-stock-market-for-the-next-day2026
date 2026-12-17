"""Within-stratum AUC of valuation-presence flags. Train-only diagnostic."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from dynamics_v84 import N
OUT=Path("Results/V92")


def sector(rel,t):
    f=rel.read_row_group(t,columns=["date_enc","Stk_enc1","Stk_enc2","relation"],use_threads=False)
    assert (f["date_enc"].to_numpy()==t).all() and 0<=t<=249
    cat=f["relation"].combine_chunks()
    keep=cat.indices.to_numpy()==cat.dictionary.to_pylist().index("industry")
    a,b=[f[k].to_numpy()[keep] for k in ("Stk_enc1","Stk_enc2")]
    _,group=connected_components(csr_matrix((np.ones(len(a)),(a,b)),shape=(N,N)),directed=False)
    counts=np.bincount(group)
    assert counts@(counts-1)==2*len(a)
    return group


def bins(x,k):
    return np.floor((rankdata(x)-.5)*k/len(x)).astype(int)


def auc(s,y,cell):
    h=np.unique(cell,return_inverse=True)[1]*3+s
    p=np.bincount(h,weights=y,minlength=h.max()+1)
    q=np.bincount(h,weights=1-y,minlength=h.max()+1)
    m=(-len(p))%3
    p,q=[np.pad(v,(0,m)).reshape(-1,3) for v in (p,q)]
    den=p.sum(1)@q.sum(1)
    num=(p*(np.cumsum(q,axis=1)-.5*q)).sum()
    return num/den if den>0 else np.nan


def run():
    key=["date_enc","Stk_enc"]
    r=pd.read_parquet("Train.parquet",columns=key+["feature007","feature008","feature009","feature010","feature012","label"])
    tick=pd.read_parquet("outputs/v19/Train_node.parquet",columns=key+["tick_log","tick_unresolved"])
    v=pd.read_parquet("outputs/v14/Train_features.parquet",columns=key+["v_ret","v_missing"])
    v["date_enc"]-=1
    # Future observations are joined solely for the post-hoc tie diagnostic.
    t=r.merge(tick,on=key,validate="1:1").merge(v,on=key,how="left",validate="1:1")
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    rows=[]
    for day,g in t[t.date_enc>=100].groupby("date_enc"):
        h=g[(g.feature008!=0)&(g.feature010!=0)&(g.feature012!=0)&(g.tick_log>0)&(g.tick_unresolved==0)]
        ind=sector(rel,day)[h.Stk_enc.to_numpy()]
        cell=25*ind+5*bins(h.feature012,5)+bins(h.tick_log,5)
        y=h.label.to_numpy(float)
        valid=(h.v_missing==0).to_numpy()
        move=valid&(h.v_ret!=0).to_numpy()
        pe=(h.feature007!=0).to_numpy(int)
        cf=(h.feature009!=0).to_numpy(int)
        for k,s in dict(joint=pe+cf,pe=pe,cf=cf).items():
            raw=auc(s,y,np.zeros(len(y)))
            np.testing.assert_allclose(raw,roc_auc_score(y,s),atol=1e-12,rtol=0)
            rows.append(dict(date_enc=day,name=k,n=len(y),raw=raw,industry=auc(s,y,ind),
                matched=auc(s,y,cell),observed=auc(s[valid],y[valid],cell[valid]) if valid.any() else np.nan,
                moving=auc(s[move],y[move],cell[move]) if move.any() else np.nan,
                nonflat=auc(s[valid],move[valid].astype(float),cell[valid]) if valid.any() else np.nan))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"daily.csv",index=False)
    rng=np.random.default_rng(921216)
    idx=np.hstack([((rng.integers(50,size=(2999,10,1))+np.arange(5))%50).reshape(2999,50)+j for j in [0,50,100]])
    results=[]
    for name,g in d.groupby("name"):
        for k in ["raw","industry","matched","observed","moving","nonflat"]:
            z=g[k].to_numpy()
            lo,hi=np.quantile(np.nanmean(z[idx],axis=1),[.025,.975])
            results.append(dict(name=name,metric=k,mean=np.nanmean(z),low=lo,high=hi,
                          **{str(100+j):np.nanmean(z[j:j+50]) for j in [0,50,100]}))
    a=pd.DataFrame(results)
    a.to_csv(OUT/"summary.csv",index=False)
    print(a.round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
