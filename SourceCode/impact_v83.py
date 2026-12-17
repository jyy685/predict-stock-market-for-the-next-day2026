"""Matched comparisons of same-day price impact relative to the liquidity grid."""
from pathlib import Path
import numpy as np
import pandas as pd
from cycle_v75 import load
OUT=Path("Results/V83")


def bucket(v):
    return np.minimum(4,np.floor(pd.Series(v).rank(method="average",pct=True).to_numpy()*5).astype(int))


def contrast(code,signal,reverse,seed):
    order=np.lexsort((seed,signal,code))
    group=code[order]
    counts=np.bincount(group,minlength=250)
    slot=np.arange(len(group))-(counts.cumsum()-counts)[group]
    size=counts[group]
    low=(slot<size//2)&(size>=4)
    high=(slot>=(size-size//2))&(size>=4)
    assert not (low&high).any()
    np.testing.assert_array_equal(np.bincount(group[low],minlength=250),np.bincount(group[high],minlength=250))
    out={}
    for key,pick in [("up",group>=125),("down",group<125),("both",np.ones(len(group),bool))]:
        left=order[low&pick]
        right=order[high&pick]
        assert len(left)==len(right)
        out["pairs_"+key]=len(left)
        out[key]=np.mean(reverse[right]-reverse[left]) if len(left) else np.nan
    return out


def run():
    x=load()
    y=pd.read_parquet("Train.parquet",columns=["sample_id","label"]).set_index("sample_id").label
    reset=pd.read_csv("Results/V75/inputs.csv",index_col=0).flat_gap< -2
    rows=[]
    rng=np.random.default_rng(831216)
    for day,g in x.groupby("date_enc"):
        if day<100 or reset.loc[day]:
            continue
        t=g[(g.v_ret!=0)&(abs(g.v_ret)<.098)]
        v,tur,m,l=t[["v_ret","turn","feature012","liq"]].to_numpy(float).T
        relative=np.log((abs(v)+1e-5)*1e6/(tur+30)/(m-g.feature012.min()+.004))
        cycle=np.log1p(l)
        code=125*(v>0)+25*bucket(m)+5*bucket(abs(v))+bucket(tur)
        realized=y.loc[t.sample_id].to_numpy(float)
        flip=np.where(v>0,1-realized,realized)
        tie=rng.random(len(t))
        for k,s in dict(surprise=relative-cycle,low_turn=-tur,today=relative,low_grid=-cycle).items():
            rows.append(dict(day=day,name=k,**contrast(code,s,flip,tie)))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"daily.csv",index=False)
    dates=np.arange(100,250)
    ix=np.hstack([((rng.integers(0,50,(2999,10,1))+np.arange(5))%50).reshape(2999,50)+j
                   for j in [0,50,100]])
    signs=rng.choice([-1,1],size=(2999,len(dates)))
    out=[]
    for k,g in r.groupby("name"):
        full=g.set_index("day").reindex(dates)
        for direction in ["both","up","down"]:
            z=full[direction].to_numpy(float)
            lo,hi=np.nanquantile(np.nanmean(z[ix],axis=1),[.025,.975])
            out.append(dict(name=k,side=direction,days=np.isfinite(z).sum(),
                            n=full["pairs_"+direction].sum(),diff=np.nanmean(z),low=lo,high=hi,
                            beats=int((np.nanmean(z)>np.nanmean(z*signs,axis=1)).sum()),
                            **{str(100+j):np.nanmean(z[j:j+50]) for j in [0,50,100]}))
    # Post-hoc paired contrast. Same days and groups, different ordering rules.
    wide=r.set_index(["day","name"])
    extra=[]
    for key in ["today","low_turn","low_grid"]:
        for side in ["both","up","down"]:
            z=(wide.xs("surprise",level="name")[side]-wide.xs(key,level="name")[side]).reindex(dates).to_numpy()
            lo,hi=np.nanquantile(np.nanmean(z[ix],axis=1),[.025,.975])
            extra.append(dict(reference=key,side=side,diff=np.nanmean(z),low=lo,high=hi))
    pd.DataFrame(extra).to_csv(OUT/"paired.csv",index=False)
    s=pd.DataFrame(out)
    print(s.round(6).to_string(index=False))
    s.to_csv(OUT/"summary.csv",index=False)


if __name__=="__main__":
    run()
