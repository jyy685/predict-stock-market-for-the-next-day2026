"""Chronological replay of date-level selection, grouping identical past orders."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT=Path("Results/V67")
METRICS=["overall","fixed12","far","four"]
BASE="V21/V21"


def measure(x, daily):
    n=daily["size"].to_numpy(float)
    p=daily["sum"].to_numpy(float)
    assert len(x)==len(n)==50
    w=np.outer(p,n-p)
    i,j=np.triu_indices(50,1)
    signs=np.sign(x.to_numpy().T[:,i]-x.to_numpy().T[:,j]).astype(np.int8)
    def calc(mask):
        return .5+signs@(mask[i,j]*(w[i,j]-w[j,i]))*.5
    def groups(sets):
        mask=np.zeros((50,50))
        for ix in sets:
            idx=np.ix_(ix,ix)
            mask[idx]+=1/w[idx].sum()
        return mask/len(sets)
    far=np.abs(np.subtract.outer(np.arange(50),np.arange(50)))>=12
    four=np.array(list(combinations(range(17),4)))+11*np.arange(4)
    assert four.shape==(2380,4) and np.diff(four,axis=1).min()==12
    weights=[np.ones_like(w)/w.sum(),groups([np.arange(k,50,12) for k in range(12)]),
             far/w[far].sum(),groups(four)]
    return pd.DataFrame({k:calc(m) for k,m in zip(METRICS,weights,strict=True)},index=x.columns),signs


def run():
    d=pd.read_csv("Results/V61/daily.csv",index_col="date_enc")
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","label"])
    daily=raw.groupby("date_enc").label.agg(["sum","size"])
    old=pd.read_csv("Results/V61/routes.csv",index_col="model")
    scores,signs=[],[]
    for start in [100,150,200]:
        days=np.arange(start,start+50)
        vals,order=measure(d.loc[days],daily.loc[days])
        np.testing.assert_allclose(vals.overall,old.loc[vals.index,str(start)],atol=1e-10,rtol=0)
        scores.append(vals)
        signs.append(order)
    pd.concat(scores,keys=[100,150,200],names=["start","model"]).to_csv(OUT/"scores.csv")
    sets=np.array(list(combinations(range(17),4)))+11*np.arange(4)
    check=[]
    for t,start in enumerate([100,150,200]):
        s=d.loc[start:start+49]
        u=daily.loc[start:start+49]
        y=u["sum"].to_numpy()[sets]
        w=y[:,:,None]*(u["size"].to_numpy()[sets]-y)[:,None,:]
        for col in [BASE,"V54/direct"]:
            r=s[col].to_numpy()[sets]
            gap=r[:,:,None]-r[:,None,:]
            z=(((gap>0)+.5*(gap==0))*w).sum((1,2))/w.sum((1,2))
            np.testing.assert_allclose(z.mean(),scores[t].loc[col,"four"],rtol=0,atol=1e-12)
            if col==BASE:
                ref=z
            else:
                check.append(dict(start=start,min_count=np.bincount(sets.ravel()).min(),
                                  max_count=np.bincount(sets.ravel()).max(),
                                  direct_win=(z>ref).mean(),delta=(z-ref).mean()))
    pd.DataFrame(check).to_csv(OUT/"four_check.csv",index=False)
    summary,detail,corr=[],[],[]
    for t in [1,2]:
        nxt=100+50*t
        past=sum(scores[:t])/t
        _,grp=np.unique(np.hstack(signs[:t]),axis=0,return_inverse=True)
        a=past.groupby(grp).mean()
        b=scores[t].groupby(grp).mean()
        members=pd.Series(past.index).groupby(grp).agg("|".join)
        base=past.loc[BASE]
        delta=b-scores[t].loc[BASE]
        higher=a.overall>base.overall+1e-12
        passed=a.fixed12>base.fixed12+1e-12
        for status,ix in dict(pass_both=higher&passed,veto=higher&~passed,
                              other=~higher,all_groups=np.ones(len(a),bool)).items():
            diff=delta.loc[ix]
            rep=members.loc[ix].str.split("|",regex=False).str[0]
            orders=np.hstack(signs[:t])[past.index.get_indexer(rep)]
            pair_i,pair_j=np.triu_indices(len(rep),1)
            similarity=(orders[pair_i]==orders[pair_j]).mean() if len(pair_i) else np.nan
            summary.append(dict(start=nxt,status=status,n=len(diff),agreement=similarity,
                                **{"wins_"+k:int((diff[k]>1e-12).sum()) for k in METRICS},
                                **{"delta_"+k:diff[k].mean() for k in METRICS}))
            if status!="all_groups":
                detail.append(pd.concat([members.rename("group"),a.add_prefix("past_"),
                                         b.add_prefix("next_"),delta.add_prefix("delta_")],axis=1)
                              .loc[ix].assign(start=nxt,status=status))
        for k in METRICS:
            best=a[k].idxmax()
            corr.append(dict(start=nxt,rule=k,groups=len(a),winner=members[best],past=a.loc[best,k],
                             **{"rho_"+j:spearmanr(a[k],b[j]).statistic for j in METRICS},
                             **{"next_"+j:b.loc[best,j] for j in METRICS}))
    pd.concat(detail).to_csv(OUT/"groups.csv",index=False)
    for name,data in [("screen",summary),("transfer",corr)]:
        frame=pd.DataFrame(data)
        print(frame.round(5).to_string(index=False))
        frame.to_csv(OUT/(name+".csv"),index=False)


if __name__=="__main__":
    run()
