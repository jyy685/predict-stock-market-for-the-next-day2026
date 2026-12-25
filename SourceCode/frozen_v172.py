"""From one pre-outcome snapshot to a V171 mirror.mixed market adjustment."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from pathlib import Path
from threadpoolctl import threadpool_limits
import price_v14 as price
import features_v14 as ft
from mirror_v169 import one
from lattice_v143 import read
ROOT=Path('Results/V172')
COLS=['move.end','move.body','move.eff']
def features(raw):
    rows=[]
    assert set(raw)==set(price.INPUTS)
    for d,g in raw.groupby('date_enc'):
        g=g.reset_index(drop=True)
        a,_=ft.snapshot(g)
        for k in ('v_missing','v_ret','v_gap','v_range','v_pullback','v_bounce'):g[k]=a[k]
        f,_=one(g)
        v=g.up_lag0
        rows.append(dict(date_enc=d,end=-f['move.end'],body=f['move.body'],eff=-f['move.eff'],b=v[v>=0].mean()))
    z=pd.DataFrame(rows).set_index('date_enc')
    assert np.isfinite(z).all().all()
    return z
def design(f):
    h=f.b.to_numpy()-.5
    return np.column_stack([np.ones(len(h)),abs(h),h])
def adjust(tr,v):
    assert tr.index.max()<=249 and tr.index.max()<=min(v.index)-2
    y=tr.iloc[:,:3].to_numpy()
    b=np.linalg.lstsq(design(tr),y,rcond=None)[0]
    x=y-design(tr)@b
    t=v.iloc[:,:3].to_numpy()-design(v)@b
    out=[]
    for a,q in zip(x.T,t.T):
        s=np.sort(a)
        out.append((np.searchsorted(s,q,'left')+np.searchsorted(s,q,'right')+1)/(len(s)+1)-1)
    return pd.Series(.15*np.mean(out,axis=0)*v.b.between(.2,.8).to_numpy(),index=v.index)
def replay():
    import conditional_v171 as c
    from adjust_v167 import inputs,history
    f=pd.concat([features(price.raw(i)) for i in ('Train','Validation')])
    t=c.factors()
    np.testing.assert_allclose(f.iloc[:,:3],t[COLS],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(f.b,history().b,atol=1.e-13,rtol=0)
    rows=[]
    for tag in ('100','150','200','offset_75','offset_125','offset_175','frozen','validation','early'):
        o,m,y,j,base,q=inputs(tag)
        d=m.days
        tr=f.loc[:o-2]
        z=adjust(tr,f.loc[d])
        err=abs(z-c.conditional(t,o,d)['mirror.mixed']).max()
        assert err<1.e-12
        if tag=='validation':
            np.testing.assert_allclose(z,pd.concat([adjust(tr,f.loc[[k]]) for k in d]),atol=1.e-12,rtol=0)
        use=d[j]>=175 if tag=='frozen' else np.ones(len(y),bool)
        a=roc_auc_score(y[use],base[use])
        b=roc_auc_score(y[use],(base+z.to_numpy()[j])[use])
        if tag!='early':
            old=read('Results/V171/folds.csv').loc['mirror.mixed',tag]
            assert abs(b-a-old)<1.e-11
        rows.append(dict(tag=tag,base=a,adjusted=b,gain=b-a,max_error=err))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(ROOT/'replay.csv',index=False)
    f.loc[:249].to_csv(ROOT/'train_features.csv')
if __name__=='__main__':
    with threadpool_limits(1):replay()

