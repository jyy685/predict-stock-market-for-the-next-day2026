"""Turnover and liquidity diversity in units of current price dispersion."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from lattice_v143 import inputs,load,read,OUT as GRID
from mirror_v146 import mirror
from market_only_v138 import evaluate
from replay_v147 import distance
OUT=Path('Results/V148')
def snap(g):
    a,t,l,r,check=inputs(g)
    x=r-r[a.up_lag0.to_numpy()==0].max()
    v=x[(x!=0)&(abs(x)<15000)]
    cnt=np.bincount(abs(v))
    d=dict(span=np.median(a.v_range.to_numpy(float))*1.e5,
           gap=np.ptp(np.quantile(a.v_gap,[.25,.75]))*1.e5,turn=np.median(t)+30)
    rare=cnt[abs(v)]<=np.quantile(cnt[cnt>0],.99)
    off=(abs(abs(v)-10000)>200)&(abs(abs(v)-5000)>200)
    for k,mask in [('rare',rare),('off',off)]:
        u=mirror(v[mask],1)
        d.update({k+'.'+j:u[j] for j in ('expected_cos','excess','cos')})
        d[k+'_removed']=(~mask).sum()
    return d
def make(split):
    z=pd.DataFrame([dict(date_enc=d,**snap(g)) for d,g in load(split).groupby('date_enc')]).set_index('date_enc')
    z.to_csv(OUT/(split+'_audit.csv'))
    f=read(GRID/(split+'.csv'))
    assert z.index.equals(f.index)
    q=f['low.div']*f['turn.div']
    s=f['low.div']*z.turn
    r={'Q':q,'medianQ':s,'ratio':f['low.div']/f['turn.div'],'root.medabs':np.sqrt(q)/f['move.medabs']}
    for name,scale in [('iqr',f['move.iqr']),('price',f['move.div']),('span',z.span),('gap',z.gap)]:
        r['Q.'+name]=q/scale
        r['root.'+name]=np.sqrt(q)/scale
        r['median.'+name]=s/scale
        r['medianRoot.'+name]=np.sqrt(s)/scale
    r=pd.DataFrame(r).join(z.loc[:,z.columns.str.contains(r'[.]')])
    assert np.isfinite(r.to_numpy()).all()
    r.to_csv(OUT/(split+'.csv'))
    return r
def run():
    f=pd.concat([make(s) for s in ['Train','Validation']])
    evaluate(lambda tag,days,*_:f.loc[days],OUT)
    distance(OUT)
    valid=f.iloc[250:]
    tr=f.iloc[:250]
    shift=pd.DataFrame(dict(shift_sd=(valid.median()-tr.median())/tr.std(),
        between_sd=tr.groupby(tr.index//10).mean().std()/tr.std()))
    shift.to_csv(OUT/'shift.csv')
if __name__=='__main__':
    with threadpool_limits(1):run()

