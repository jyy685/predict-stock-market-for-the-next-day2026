"""Cutoff invariance, replay, and accounting checks."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from integrate_v60 import OUT, CACHE, data, moments, response, precision, scenario, nodes, logit, write

def check():
    keys,day,x,_=data.inputs()
    day=day.join(pd.read_parquet('outputs/market_v5/daily.parquet',columns=['dispersion5','date_enc'],
                    filters=[('date_enc','<',250)]))
    stats=moments(keys,x)
    checks=[]
    for start in [100,150,200]:
        n=start-1
        intercept=logit(stats[0][:n].mean())
        coef=response(stats,n)
        altered=[a.copy() for a in stats]
        for a in altered:
            a[n:]=np.nan
        np.testing.assert_array_equal(coef,response(altered,n))
        ref=day.iloc[:n][data.v.CONTEXT]
        (_, _),(k,_)=precision(day,ref,stats[0],intercept)
        # Keep only the selected snapshot and earlier history. Perturb gap and future labels.
        short=day.iloc[:start+1].copy()
        short.iloc[n]=2.
        (k0,_),(k1,_)=precision(short,ref,altered[0],intercept)
        np.testing.assert_allclose(k1[start],k[start],atol=1e-10)
        with np.load(f"outputs/v21/{start}.npz") as z:
            level=z['V21'][z["date"]==start].mean()
        obs=x[data.blocks(keys)[start]]
        mu=1/(1+np.exp(-intercept-.4*level))
        a=scenario(obs,coef,mu,k0[start],k1[start])
        with np.load(CACHE/(str(start)+".npz")) as z:
            err=max(abs(z['integral'][:len(a)]-a[:,3]))
        assert err<1e-9
        checks.append(dict(start=start,replay_error=err,mean_error=np.max(abs(a.mean(0)-mu))))
    for mu in [.02,.12,.5,.93,.98]:
        for k in [.6,4.9,22]:
            nodes(mu,k,9)
    t=pd.read_csv(OUT/'summary.csv')
    assert set(t.loc[t.screen,"model"])=={"integral","rank_integral"}
    v=pd.read_csv(OUT/'validation.csv').set_index("model")
    assert (v.loc[['integral','rank_integral']].max_loo<0).all()
    c=pd.read_csv(OUT/'cross.csv')
    np.testing.assert_allclose(c['rank']+c.spread,c.total,atol=1e-10)
    write(checks,"checks")
    print(checks)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
