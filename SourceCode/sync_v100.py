"""Oriented edge synchronisation within the five histories on one snapshot."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from event_v96 import panel,valid,read,N,HIST
from response_v98 import scoring,interval
from review_v24 import PRIMARY,SHIFTS,TRAIN
OUT=Path("Results/V100")


def pressure(a,b,i,j,w=None):
    disagree=a[i]!=a[j]
    pos=a[i][disagree].astype(int)
    end=(b[i]+b[j])[disagree].astype(int)
    freq=np.bincount(3*pos+end,weights=None if w is None else w[disagree],minlength=6).reshape(2,3)
    freq=freq/freq.sum(1,keepdims=True)
    lead=freq[1,2]-freq[0,0]
    reverse=freq[0,2]-freq[1,0]
    return lead-reverse,lead,reverse


def snapshot(g,z,industry,seed):
    lim=[f"up_lag{i}" for i in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    ok=np.zeros(N,bool)
    ok[ids]=True
    sign=np.zeros((5,N),np.int8)
    sign[:,ids]=h[lim].to_numpy().T
    gap=np.zeros(N,np.int8)
    gap[ids]=(h.v_gap.to_numpy()>1.5e-5)
    turn=np.zeros(N)
    turn[ids]=h.feature011
    edges=z["k"]
    u,v=edges//N,edges%N
    keep=ok[u]&ok[v]&(turn[u]!=turn[v])
    u,v=u[keep],v[keep]
    hi=turn[u]>turn[v]
    i,j=np.where(hi,u,v),np.where(hi,v,u)
    w=z["w"][keep].astype(float)
    main,fwd,rev=pressure(sign[1],sign[0],i,j)
    # All-pairs expectation excluding turnover ties.
    ordered=ids[np.argsort(turn[ids])]
    cuts=np.searchsorted(turn[ordered],turn[ordered],side='left')
    a,b=sign[1,ordered],sign[0,ordered]
    counts=np.zeros((2,3))
    for y in range(2):
        mask=a==y
        for last in range(2):
            q=np.r_[0,np.cumsum((~mask)&(b==last))][cuts]
            s=mask
            counts[y]+=np.bincount(b[s]+last,weights=q[s],minlength=3)
    f=counts/counts.sum(1,keepdims=True)
    approx=f[1,2]-f[0,0]-f[0,2]+f[1,0]
    cross=industry[i]!=industry[j]
    hist=[pressure(sign[k],sign[k-1],i,j)[0] for k in range(2,5)]
    other=pressure(gap,sign[0],i,j)[0]
    result=dict(main=main,lead=fwd,reverse=rev,allpairs=approx,residual=main-approx,
           previous=hist[0],older=hist[1],oldest=hist[2],innovation=main-np.mean(hist),
           overnight=pressure(sign[1],gap,i,j)[0],intraday=other,
           cross=pressure(sign[1],sign[0],i[cross],j[cross])[0],
           within=pressure(sign[1],sign[0],i[~cross],j[~cross])[0],
           weighted=pressure(sign[1],sign[0],i,j,w)[0])
    rng=np.random.default_rng(seed)
    perm=ids[rng.permutation(len(ids))]
    mapping=np.zeros(N,int)
    mapping[ids]=perm
    x,y=mapping[i],mapping[j]
    hi=turn[x]>turn[y]
    use=turn[x]!=turn[y]
    result["fake"]=pressure(sign[1],sign[0],np.where(hi,x,y)[use],np.where(hi,y,x)[use])[0]
    return result


def windows(d):
    return pd.concat([d.loc[TRAIN[tag][1]:TRAIN[tag][2]].assign(period=tag).reset_index()
                     for tag in PRIMARY+SHIFTS+["frozen"]],ignore_index=True)


def run():
    ind=np.load(HIST/"industry.npy")
    rows=[]
    for t,g in panel().groupby("date_enc"):
        rows.append(dict(date_enc=t,**snapshot(g,read(t),ind[t],1001216+t)))
    x=pd.DataFrame(rows).set_index("date_enc")
    x.to_csv(OUT/"inputs.csv")
    f=windows(x)
    s=scoring(f,OUT)
    lo,hi=interval(f,"main")
    pd.DataFrame([dict(low=lo,high=hi)]).to_csv(OUT/"ci.csv",index=False)
    print(s.round(6).to_string(),lo,hi)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
