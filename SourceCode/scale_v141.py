"""Calibrate the baseline level with single-date information only."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
from market_only_v138 import evaluate
from stat_v135 import OUT as HIST,labels,auc
OUT=Path('Results/V141')
def check(q):
    p,n=pd.concat([labels(s) for s in ['Train','Validation']]).to_numpy(float).T
    rows=[]
    rng=np.random.default_rng(141)
    null=[]
    for i in range(0,275,25):
        j=slice(i,i+25)
        u=rankdata(q[j])-13
        v=rankdata(p[j]/n[j])-13
        scale=np.linalg.norm(u)*np.linalg.norm(v)
        rows.append(dict(start=i,diversity=np.exp(q[j]).mean(),up=(p[j]/n[j]).mean(),rho=u@v/scale,
                       auc=auc(q[j],p[j],n[j])[0]))
        if i<250:
            idx=rng.random((4999,5)).argsort(axis=1)
            null.append(v.reshape(5,5)[idx].reshape(-1,25)@u/scale)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'blocks.csv',index=False)
    obs=tab.rho[:10].mean()
    res=(1+(np.mean(null,0)>=obs).sum())/5000
    pd.DataFrame([dict(obs=obs,p_descriptive=res)]).to_csv(OUT/'null.csv',index=False)
    print(tab.round(5).to_string(index=False),obs,res)
def run():
    flow=pd.read_csv('Results/V139/diversity.csv',index_col=0,float_precision='round_trip')
    f=pd.concat([pd.read_csv(HIST/(s+'.csv'),index_col=0,float_precision='round_trip') for s in ['Train','Validation']])
    grid=pd.concat([pd.read_parquet('outputs/v19/'+s+'_daily.parquet') for s in ['Train','Validation']])
    assert f.index.equals(grid.index) and f.index.equals(flow.index)
    q=-np.log(-flow.quiet.to_numpy())
    check(q)
    z=pd.DataFrame(dict(active=-np.log(-flow.active),turn=np.log(grid.turn_mass),price=np.log(grid.step_price),
            span=np.log(f['state.span']),width=np.log(f['state.width']),
            history=f[['breadth.lag'+str(i) for i in range(1,5)]].std(axis=1)))
    assert np.isfinite(z.to_numpy()).all()
    def forecast(tag,days,origin,p,n):
        k=origin-1
        assert k-1<=min(248,days.min()-2)
        v=((z-z.iloc[:k].mean())/z.iloc[:k].std(ddof=0)).to_numpy()
        a=v[:k]
        c=a.T@(q[:k]-q[:k].mean())
        w=pd.DataFrame(q[days,None]-v[days]*(c/k),columns=z.columns,index=days)
        w['average']=w.mean(axis=1)
        w['ridge']=q[days]-v[days]@np.linalg.solve(a.T@a+k*np.eye(a.shape[1]),c)
        return w
    evaluate(forecast,OUT)
if __name__=='__main__':
    with threadpool_limits(1):run()

