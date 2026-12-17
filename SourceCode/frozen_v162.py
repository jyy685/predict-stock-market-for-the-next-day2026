"""Daily-only one.close replay. Inputs must be a single pre-outcome snapshot."""
import numpy as np
import pandas as pd
import price_v14 as price
import features_v14 as ft
from pathlib import Path
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from lattice_v143 import FIELDS,LAGS,read
from ties_v154 import extend
from diagnose_v156 import weight
OUT=Path('Results/V162')
def collision(x):
    count=np.unique(x,return_counts=True)[1]
    return float(count@(count-1))/(len(x)*(len(x)-1))
def day(g):
    assert set(g)==set(price.INPUTS) and g.date_enc.nunique()==1
    g=g.sort_values('Stk_enc').reset_index(drop=True)
    z,_=ft.snapshot(g)
    ok=g[FIELDS].ne(0).all(axis=1)&g.up_lag0.ge(0)&z.v_missing.eq(0)
    assert ok.sum()>.90*len(g)
    r,op,h,l,a=z.loc[ok,['v_ret','v_gap','v_pullback','v_bounce','v_range']].to_numpy(float).T
    t,y,k,b=g.loc[ok,['feature011','feature014','feature013','up_lag0']].to_numpy(float).T
    direction=g.loc[ok,LAGS].to_numpy(float)
    sign=2*direction[(direction>=0).all(1)]-1
    eig=np.linalg.eigvalsh(sign.T@sign/len(sign))
    close=1+r
    hi,lo=close+h,close-l
    valid=(abs(op)<.14999)&(abs(r)<.14999)&(a<.29999)&(1+op<=hi+2.e-5)&(1+op>=lo-2.e-5)&(lo>0)
    spread=np.log(hi[valid])-np.log(lo[valid])
    hot=spread[t[valid]>np.median(t[valid])]
    u=k-k[b==0].max()
    tick,align=price.spacing(u)
    assert align>.99
    v=np.rint(u/tick).astype(int)
    v=v[(v!=0)&(abs(v)<15000)]
    up=(v>0).sum()
    down=len(v)-up
    c=collision(abs(v))
    return dict(hot=np.median(hot),spectral=eig[-1]/eig.sum(),span=np.median(a),
        Q=np.log((1/collision(t))*(1/collision(y[t<=np.median(t)]))),
        mirror=-up*down*c/np.sqrt((up+up*(up-1)*c)*(down+down*(down-1)*c)),
        close=max(0.,-np.mean((l-h)/(a+1.e-7))/2))
def daily(raw):
    f=pd.DataFrame([dict(date_enc=d,**day(g)) for d,g in raw.groupby('date_enc')]).set_index('date_enc')
    assert np.isfinite(f.to_numpy()).all()
    return f
def predict(tr,v):
    assert tr.index.max()<=249 and tr.index.max()<=v.index.min()-2
    def gate(k):return weight(tr[k].to_numpy(),v[k].to_numpy())
    def rank(k):return extend(tr[k].to_numpy(),v[k].to_numpy())
    def tail(k):
        x,y=tr[k].to_numpy(),v[k].to_numpy()
        if k=='span':x,y=np.log(x),np.log(y)
        a,b,d=np.quantile(x,[.25,.75,.95])
        return -np.expm1(-np.maximum(0,(y-d)/(b-a)))
    w=np.maximum(gate('hot'),gate('spectral'))
    shock=np.maximum(tail('span'),tail('Q'))
    return pd.Series((1-w)*rank('mirror')+w*(rank('Q')-shock*v.close.to_numpy()),index=v.index)
def replay():
    from recenter_v158 import more_features
    base=more_features()
    f=pd.concat([daily(price.raw(s)) for s in ('Train','Validation')])
    c=pd.concat([read('Results/V161/'+s+'_state.csv') for s in ('Train','Validation')])
    base['close']=c.close
    err=(base[f.columns]-f).abs().max()
    print(err,flush=True)
    np.testing.assert_allclose(f,base[f.columns],rtol=0,atol=1.e-12)
    raw=pd.concat([pd.read_parquet(s+'.parquet',columns=['date_enc','label']) for s in ['Train','Validation']])
    checks=[]
    for tag,o,a,b in [('100',100,100,149),('150',150,150,199),('200',200,200,249),('early',50,50,274),('frozen',100,150,249),('validation',250,250,274)]:
        z=predict(f.loc[:o-2],f.loc[a:b])
        old=read('Results/V161/'+tag+'.csv')['one.close']
        np.testing.assert_allclose(old,z,atol=1.e-12,rtol=0)
        r=raw[raw.date_enc.between(a,b)]
        check=roc_auc_score(r.label,r.date_enc.map(z))
        checks.append(dict(tag=tag,error=np.max(abs(old-z)),auc=check))
    f.loc[:249].to_csv(OUT/'train_features.csv')
    df=pd.DataFrame(checks)
    df.to_csv(OUT/'replay.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):replay()

