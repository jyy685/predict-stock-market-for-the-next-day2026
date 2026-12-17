"""Single predictor conditional mean, and concentration diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from stat_v135 import OUT as HIST,FIXED
from market_only_v138 import evaluate
OUT=Path('Results/V139')
def byday(g):
    a=g.feature014.to_numpy(float)
    r=g.feature013.to_numpy(float)
    b=g.up_lag0.to_numpy(int)
    t=g.feature011.to_numpy(float)
    def diversity(keep):
        _,count=np.unique(a[keep],return_counts=True)
        assert keep.sum()>10
        return -(count@count)/float(keep.sum()**2)
    up=diversity(b==1)
    down=diversity(b==0)
    high=diversity(t>np.median(t))
    low=diversity(t<=np.median(t))
    return dict(exmin=diversity(a!=a.min()),exmode=diversity(a!=g.feature014.mode().iloc[0]),
        exflat=diversity((r!=0)&(r!=max(r[(b==0)&(r!=0)]))),
        rising=up,other=down,updiff=up-down,active=high,quiet=low,actdiff=high-low)
def build():
    src=[]
    for split in ['Train','Validation']:
        g=pd.read_parquet(split+'.parquet',columns=['date_enc','feature011','feature013','feature014','up_lag0'])
        t=pd.DataFrame([dict(date_enc=d,**byday(a)) for d,a in g.groupby('date_enc')]).set_index('date_enc')
        src.append(t)
    div=pd.concat(src)
    div.to_csv(OUT/'diversity.csv')
    fields=list(FIXED)[:-1]+['raw.f014.hhi','raw.f014.entropy','price.pullback.q99']
    f=pd.concat([pd.read_csv(HIST/(s+'.csv'),index_col=0,float_precision='round_trip') for s in ('Train','Validation')])[fields]
    assert f.index.equals(div.index)
    def forecast(tag,days,origin,p,n):
        train=np.arange(origin-1)
        assert train.max()<=days.min()-2 and train.max()<=248
        y=p[train]/n[train]
        z=div.loc[days].copy()
        for k in f:
            a=f[k].to_numpy()
            s=np.sort(a[train])
            u=(np.searchsorted(s,a,'left')+np.searchsorted(s,a,'right'))/(2*len(s))
            w=np.exp(-.5*((u[days,None]-u[None,train])/.15)**2)
            z['smooth.'+k]=(w@y)/w.sum(1)
        return z
    return forecast
if __name__=='__main__':
    with threadpool_limits(1):evaluate(build(),OUT)

