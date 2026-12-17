"""V121 and V122. Historical comparisons only. No Test files."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path

USE=['mean4','industry_lag','hist4','industry_sync','gap_width','ret_abs','span','b']
def history(valid=True):
    def part(a,b):
        return pd.read_csv(f'Results/V{a}/features.csv',index_col=0).join(
            pd.read_csv(f'Results/V{b}/dates.csv',index_col=0,usecols=['date_enc','b']))[USE]
    f=part(109,108)
    if valid: f=pd.concat([f,part(115,115)])
    assert f.index.tolist()==list(range(275 if valid else 250))
    assert np.isfinite(f).all().all()
    return f

def signals(tr,x):
    assert tr.index.max()<=min(249,x.index.min()-2)
    assert set(tr)==set(x)==set(USE)
    mix=lambda f:(f.b>=.2)&(f.b<=.8)
    def r(k,ratio=False,full=False):
        h=tr if full else tr[mix(tr)]
        a,b=h[k],x[k]
        if ratio: a,b=a/h.span,b/x.span
        v=np.sort(a)
        return (np.searchsorted(v,b,'left')+np.searchsorted(v,b,'right')+1)/(2*(len(v)+1))
    z=2*r('mean4',full=True)-1
    risk=(r('industry_lag')+2-r('hist4')-r('industry_sync'))/3
    def direct(scale):
        return 2*(r('mean4')+r('gap_width',scale)+r('ret_abs',scale))/3-1
    raw,adj=direct(False),direct(True)
    agree=np.where(raw*adj>0,np.sign(raw)*np.minimum(abs(raw),abs(adj)),0.)
    a=risk*mix(x).to_numpy()
    return pd.DataFrame(dict(sync=.30*z, joint=.75*a*raw, normalized=.75*a*adj,
                         consensus=.75*a*agree, hybrid=.15*z+.5*a*adj, risk=a),index=x.index)

def scores(base,dates,s):
    b=pd.Series(base)
    mu=b.groupby(dates).transform('mean').to_numpy()
    a=s.loc[dates,'risk'].to_numpy()
    v={'V19':base}
    for k in ['sync','joint','normalized','consensus','hybrid']:
        v[k]=base+s.loc[dates,k].to_numpy()
    v['confidence']=mu+(base-mu)*(1-.6*a)
    v['protected']=v['confidence']+s.loc[dates,'consensus'].to_numpy()
    return v

def run():
    f=history()
    rows=[]
    for key,end in [('100',98),('150',148),('200',198),('offset_75',73),('offset_125',123),('offset_175',173),('frozen',98),('validation',248)]:
        with np.load('outputs/v19/'+key+'.npz') as h:
            d,y,b=h['dates'],h['label'],h['both']
        x=f.loc[np.unique(d)]
        s=signals(f.loc[:end],x)
        v=scores(b,d,s)
        # Evaluate the entire pooled ranking and 12 interleaved sets of dates.
        for k,p in v.items():
            def auc(m):
                return roc_auc_score(y[m],p[m])
            sel=x.index[(x.b>=.2)&(x.b<=.8)]
            rows.append(dict(block=key,method=k,auc=roc_auc_score(y,p),mixed=auc(np.isin(d,sel)),
                        sparse=np.mean([auc(d%12==j) for j in range(12)])))
    out=pd.DataFrame(rows)
    out.to_csv('Results/V121/compare.csv',index=False)
    for group,sl in [('main',slice(0,3)),('offset',slice(3,6)),('frozen',slice(6,7)),('val',slice(7,8))]:
        m=out[out.block.isin(out.block.unique()[sl])].groupby('method')[['auc','mixed','sparse']].mean()
        print(group,m.loc['V19'].to_dict())
        print((m-m.loc['V19']).round(6))
if __name__=='__main__': run()


