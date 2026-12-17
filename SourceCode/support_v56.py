"""Support audit on already evaluated dates. No models or threshold selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri

path=Path("Results/V56")
cols=["base_chg_iqr","base_turn_iqr","base_liq_sd","breadth_decay","persistence"]
d=pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc"]+cols,
                  filters=[("date_enc","<",275)]).sort_index()
assert np.array_equal(d.index,np.arange(275))
x=pd.read_csv(path/"levels.csv").set_index("date_enc")
a=pd.read_csv(path/"panel.csv").set_index("date_enc")
rows=[]
for k in [100,150,200,250]:
    past=d.iloc[:k-1]
    q=d.iloc[k:k+50]
    def rank(c):
        z=np.sort(past[c])
        return (np.searchsorted(z,q[c])+np.searchsorted(z,q[c],side="right"))/(2*len(z))
    def normal(c):
        return ndtri(rank(c).clip(.001349898,.998650102)).clip(-3,3)
    D=np.mean([normal(c) for c in cols[:3]],axis=0)
    P=np.tanh(q.persistence.clip(lower=0).to_numpy()/.05)*normal("breadth_decay")
    np.testing.assert_allclose(P,x.loc[q.index,"P"],atol=1e-10)
    np.testing.assert_allclose(D,x.loc[q.index,"D"],atol=1e-10)
    # +/-2 on the original scale of the trend term, no validation optimization.
    y=a.loc[q.index,"mean"].to_numpy()
    n=a.loc[q.index,"size"].to_numpy()
    den=np.outer(y*n,(1-y)*n)
    pair=lambda t: .5+.5*np.sign(t[:,None]-t[None,:])
    delta=(pair(D+.25*P)-pair(D))*den/den.sum()
    tail=abs(P)>=2
    affected=tail[:,None]|tail[None,:]
    rows.append(dict(start=k,days=len(q),active=(P!=0).sum(),strong=tail.sum(),
                     simultaneous_top_quartile=((rank(cols[0])>=.75)&(rank(cols[1])>=.75)).sum(),
                     directional_hits=((P[tail]*(y[tail]-.5))>0).sum(),
                     gain=delta.sum(),strong_pairs=delta[affected].sum(),rest=delta[~affected].sum()))
out=pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(path/"support.csv",index=False)


# Compare to common references. Full prefix is retrospective for Train.
rows=[]
for cutoff in [99,249]:
    past=d.iloc[:cutoff]
    for name,begin,end in [("full_fit",0,cutoff),("historical",100,250),("validation",250,275)]:
        q=d.iloc[begin:end]
        P=np.tanh(q.persistence.clip(lower=0).to_numpy()/.05)*normal("breadth_decay")
        hi=(rank(cols[0])>=.75)&(rank(cols[1])>=.75)
        tail=abs(P)>=2
        rows.append(dict(reference_last=cutoff-1,period=name,n=len(q),joint_top=hi.sum(),
                         strong=tail.sum(),active=(P!=0).sum(),both=(hi&tail).sum(),
                         max_joint_in_25=np.convolve(hi,np.ones(25),"valid").max(),
                         max_strong_in_25=np.convolve(tail,np.ones(25),"valid").max()))
out=pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(path/"common.csv",index=False)
