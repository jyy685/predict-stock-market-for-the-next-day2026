"""Verify cache conventions from the original panel and test small exact identities."""
from itertools import permutations, product
import numpy as np
import pandas as pd
from audit_v56 import cmp,profile,coloring,score_groups,save

def test_identity():
    level=np.array([2,1,0,3,3,1,4])
    n=np.array([9,8,7,8,9,7,8])
    p=np.array([4,3,5,6,2,4,3])
    den=np.outer(p,n-p)
    expected=profile(np.arange(7),n,p,level,den*cmp(level))[0]["shuffle"]
    vals=[(cmp(np.array(i+j))*den).sum()/den.sum() for i,j in
          product(permutations(level[:5]),permutations(level[5:]))]
    np.testing.assert_allclose(expected,np.mean(vals))
    rng=np.random.default_rng(564)
    den=rng.uniform(1,100,(50,50))
    w=den*rng.random((50,50))
    for k in range(12,17):
        a=coloring(k,rng,5)
        if k==12:
            assert (a[:,12:]==a[:,:-12]).all()
        for z,res in zip(a,score_groups(a,k,[den,w])):
            ix=[np.ix_(z==i,z==i) for i in range(k)]
            np.testing.assert_allclose(res[0],np.mean([w[j].sum()/den[j].sum() for j in ix]))

def raw():
    cols=[f"up_lag{i}" for i in range(5)]
    panel=pd.concat([pd.read_parquet(key+".parquet",columns=["date_enc","feature011","feature013",*cols])
                     for key in ("Train","Validation")])
    daily=pd.read_parquet("outputs/market_v5/daily.parquet",
        columns=["date_enc","base_chg_iqr","base_turn_iqr","persistence","breadth_decay"],
        filters=[("date_enc","<",275)]).sort_index()
    a=panel.groupby("date_enc")
    for c,col in [("feature011","base_turn_iqr"),("feature013","base_chg_iqr")]:
        np.testing.assert_allclose(a[c].quantile(.75)-a[c].quantile(.25),daily[col])
    rows=[]
    w=.5**np.arange(5)
    for t,g in a:
        u=g[cols].to_numpy()
        legacy=(u==1).mean(0)@w/w.sum()
        corrected=((u==1).sum(0)/(u>=0).sum(0))@w/w.sum()
        b=[]
        for now,prev in zip(u.T[:-1],u.T[1:]):
            b.append(now[(now>=0)&(prev==1)].mean()-now[(now>=0)&(prev==0)].mean())
        rows.append(dict(date_enc=t,legacy=legacy,corrected=corrected,persistence=np.mean(b)))
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df.legacy,daily.breadth_decay,atol=1e-10)
    np.testing.assert_allclose(df.persistence,daily.persistence,atol=1e-10)
    save(df,"raw_check")
    print("Largest missing-value change in breadth:",(df.corrected-df.legacy).abs().max())
    print("support sensitivity, historical and validation")
    for col in ["legacy","corrected"]:
        from scipy.special import ndtri
        fit=np.sort(df[col].iloc[:249])
        z=(np.searchsorted(fit,df[col])+np.searchsorted(fit,df[col],side="right"))/(2*len(fit))
        strong=np.abs(ndtri(z.clip(.001349898,.998650102))*np.tanh(df.persistence.clip(lower=0)/.05))>=2
        print(col,strong.iloc[:249].sum(),strong.iloc[250:].sum())

if __name__=="__main__":
    test_identity()
    raw()
    print("Passed")
