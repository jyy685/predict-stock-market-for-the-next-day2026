"""Train-only within-day contrasts after the financial statement batch switch."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT=Path("Results/V86")
FIELDS=["feature269","feature072","feature163"]
WINDOWS=[(118,149),(150,199),(200,249)]


def rank(x):
    return (rankdata(x)-.5)/len(x)


def groups(h,t):
    assert "label" not in h and "label" not in t
    q=h.join(t,how="inner",lsuffix="_old",validate="1:1")
    q=q.loc[q.ne(0).all(1)]
    old=.5*(rank(q.feature072_old)+rank(q.feature163_old))
    current=.5*(rank(q.feature072)+rank(q.feature163))
    bins=5*(5*rank(q.feature269_old)).astype(int)+(5*rank(old)).astype(int)
    assert bins.min()>=0 and bins.max()<25
    count=np.bincount(bins,minlength=25)
    ix=np.arange(len(q))-(count.cumsum()-count)[np.sort(bins)]
    size=count[np.sort(bins)]
    n=size//2
    rows=[]
    for key,signal in {"improvement":current-old,"current":current,"old":old}.items():
        # Stable stock-key order for tied scores, never by label.
        order=np.lexsort((q.index.to_numpy(),signal,bins))
        hi,lo=order[ix>=size-n],order[ix<n]
        assert len(hi)==len(lo)>0 and np.array_equal(bins[hi],bins[lo])
        rows.append((key,q.index[hi],q.index[lo],len(q),int((signal[hi]==signal[lo]).sum())))
    return rows


def run():
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","label",*FIELDS],
                        filters=[("date_enc",">=",116)])
    assert not raw.duplicated(["date_enc","Stk_enc"]).any()
    data=raw.set_index(["date_enc","Stk_enc"]).sort_index()
    h=data.loc[116,FIELDS].copy()
    rows=[]
    for d in range(118,250):
        t=data.loc[d]
        for key,hi,lo,coverage,tied in groups(h,t[FIELDS]):
            a=t.label.loc[hi].mean()
            b=t.label.loc[lo].mean()
            rows.append(dict(day=d,name=key,n=len(t),coverage=coverage,group_n=len(hi),
                              tied=tied,high=a,low=b,diff=a-b))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/"stock_daily.csv",index=False)
    pivot=f.pivot(index="day",columns="name",values="diff")
    rng=np.random.default_rng(861216)
    blocks=[]
    for i,j in WINDOWS:
        n=j-i+1
        z=rng.integers(n,size=(3000,(n+4)//5,1))
        blocks.append(((z+np.arange(5))%n).reshape(3000,-1)[:,:n]+i-118)
    idx=np.column_stack(blocks)
    rows=[]
    for k,x in pivot.items():
        a=x.to_numpy()
        lower,upper=np.quantile(a[idx].mean(1),[.025,.975])
        rows.append(dict(name=k,mean=a.mean(),low=lower,high=upper,wins=int((a>0).sum()),
                         **{str(i):x.loc[i:j].mean() for i,j in WINDOWS}))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"stock_summary.csv",index=False)
    print(table.to_string(index=False))
    print(f.groupby("name")[["n","coverage","group_n","tied"]].sum().to_string())


if __name__=="__main__":
    run()
