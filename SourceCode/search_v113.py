"""Small sample sensitivity and simultaneous-search checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from extreme_v108 import flags,auc,masks,MAIN
from single_v110 import data
OUT=Path("Results/V113")
SIGN={"industry_lag":1,"mean4":1,"ret_abs":1,"gap_width":1,"vol5":-1,"industry_sync":-1,"hist4":-1,"compression":1}


def randomized(x,f,direction,rng):
    z=flags(x.y.to_numpy())
    keep=z!=0 if direction else np.ones(len(x),bool)
    y=(z[keep]>0) if direction else (z!=0)
    day=x.index.to_numpy()[keep]
    v=f.loc[day]
    ix=np.tile(np.arange(len(day)),(4999,1))
    for t in MAIN:
        mask=np.where((day>=t)&(day<t+50))[0]
        pieces=[mask[i:i+5] for i in range(0,len(mask),5)] if not direction else []
        if direction:
            ix[:,mask]=mask[rng.random((len(ix),len(mask))).argsort(axis=1)]
        else:
            for j in range(len(ix)):
                ix[j,mask]=np.concatenate([pieces[k] for k in rng.permutation(len(pieces))])
    p=y.sum()
    ranks=rankdata(v,axis=0)
    a=(np.vstack([y,y[ix]]).astype(float)@ranks-p*(p+1)/2)/(p*(len(y)-p))
    delta=abs(a-.5)
    mx=delta[1:].max(1)
    return pd.DataFrame(dict(name=v.columns,test="direction" if direction else "event",raw=a[0],
               p_single=(1+(delta[1:]>=delta[0]-1e-12).sum(0))/len(a),
               p_max=(1+(mx[:,None]>=delta[0]-1e-12).sum(0))/len(a),
               max95=.5+np.quantile(mx,.95)))


def run():
    x,f=data()
    rows=[]
    for tag,v in [("main",x.loc[100:]),("early",x.loc[:98]),("full",x)]:
        for group,mask in masks(v).items():
            u=v.loc[mask]
            for c in [.15,.20,.25]:
                a=flags(u.y.to_numpy(),c)
                m=a!=0
                for name,sgn in SIGN.items():
                    score=sgn*f.loc[u.index,name].to_numpy()
                    rr,dd=[],[]
                    if group=="mixed" and c==.2:
                        for i in np.flatnonzero(m):
                            keep=np.arange(len(a))!=i
                            rr.append(auc(m[keep],score[keep]))
                            dd.append(auc(a[m&keep]>0,score[m&keep]))
                    rows.append(dict(period=tag,group=group,threshold=c,days=len(a),bull=(a>0).sum(),bear=(a<0).sum(),
                                name=name,sign=sgn,event=auc(m,score),direction=auc(a[m]>0,score[m]),
                                event_min=min(rr,default=np.nan),event_max=max(rr,default=np.nan),
                                dir_min=min(dd,default=np.nan),dir_max=max(dd,default=np.nan)))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"sensitivity.csv",index=False)
    z=s[(s.group=="mixed")&s.name.isin(["industry_lag","mean4"])]
    print(z.round(4).to_string(index=False))
    u=x.loc[100:]
    u=u.loc[flags(u.b)==0]
    rng=np.random.default_rng(1131216)
    r=pd.concat([randomized(u,f,d,rng) for d in [False,True]])
    r.to_csv(OUT/"random.csv",index=False)
    print(r[r.name.isin(SIGN)].round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
