"""Direction controls and a decomposition of five-day sign concentration."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from lattice_v143 import load,LAGS,FIELDS,labels,auc,read
from diagnose_v156 import split,weight,mix
from recenter_v158 import more_features,correct,excess
from check_v157 import assess
from verify_v136 import ref
OUT=Path('Results/V161')
def snapshot(g):
    a=g.loc[g[FIELDS].ne(0).all(axis=1)&g.v_missing.eq(0)&g.up_lag0.ge(0)]
    flags=a[LAGS].to_numpy(float)
    z=2*flags[(flags>=0).all(1)]-1.
    h=z-z.mean(0)
    C=z.T@z/len(z)
    R=h.T@h/len(h)
    mu=z.mean(0)
    np.testing.assert_allclose(C,R+np.outer(mu,mu),atol=1.e-10,rtol=0)
    price=a.v_ret.to_numpy(float)
    intra=a.v_intra.to_numpy(float)
    loc=(a.v_bounce.to_numpy(float)-a.v_pullback.to_numpy(float))/(a.v_range.to_numpy(float)+1.e-7)
    return dict(projection=np.mean(mu**2),residual=np.linalg.eigvalsh(R)[-1]/np.trace(R),
        eigen=np.linalg.eigvalsh(C)[-1]/5,
        intraday=np.maximum(0,-np.mean(np.sign(intra))/2),
        close=np.maximum(0,-np.mean(loc)/2),open=np.maximum(0,-np.mean(np.sign(a.v_gap.to_numpy(float)))/2))
def make(s):
    a=pd.DataFrame([dict(date_enc=d,**snapshot(g)) for d,g in load(s).groupby('date_enc')]).set_index('date_enc')
    a.to_csv(OUT/(s+'_state.csv'))
    return a
def score(f,origin,days):
    tr,v=split(f,origin,days)
    m,q,w,branch=correct(f,origin,days)
    get=lambda name:weight(tr[name],v[name])
    hot=get('hot')
    g=np.maximum(hot,get('spectral'))
    span=excess(np.log(tr.span.to_numpy()),np.log(v.span.to_numpy()))
    vol=excess(tr.Q.to_numpy(),v.Q.to_numpy())
    history=v.past.to_numpy()
    today=v.breadth.to_numpy()
    d=np.maximum(0,.5-today)
    signal=dict(today=d,change=.5*np.maximum(0,history-today),week=np.maximum(0,.5-(today+history)/2),
        intraday=v.intraday.to_numpy(),close=v.close.to_numpy(),
        agree=np.minimum(v.open.to_numpy(),d),persistent=np.sqrt(d*np.maximum(.5-history,0)))
    out={}
    for k,u in [('amp',span),('both',np.minimum(span,vol)),('one',np.maximum(span,vol))]:
        for key,t in signal.items():
            out[k+'.'+key]=mix(m,q-u*t,g)
    for name in ['projection','residual']:
        out[name]=mix(m,q-span*d,np.maximum(hot,get(name)))
    return pd.DataFrame(out,index=days)
def run():
    f=more_features()
    tr=f.iloc[:250].join(make('Train'))
    rows=[]
    p,n=labels('Train').to_numpy(float).T
    for o in (75,100,125,150,175,200):
        days=np.arange(o,o+50)
        z=score(tr,o,days)
        base=ref(str(o) if o%50==0 else 'offset_'+str(o)).complete()[0]
        for k in ['amp.today','projection','residual']:
            rows.append(dict(origin=o,method=k,delta=auc(z[k].to_numpy(),p[days],n[days])[0]-base))
    pd.DataFrame(rows).to_csv(OUT/'train_check.csv',index=False)
    f=f.join(pd.concat([read(OUT/'Train_state.csv'),make('Validation')]))
    np.testing.assert_allclose(f.eigen,f.spectral,atol=1.e-12,rtol=0)
    def predict(tag,days,origin,p,n):
        a=score(f,origin,days)
        path=Path('Results/V159')/(tag+'.csv')
        if path.exists():np.testing.assert_allclose(a['amp.today'],read(path)['either.amp'],atol=1.e-12,rtol=0)
        return a
    z=assess(predict,OUT)
    print(z[['gain3','wins3','dfrozen','validation','d18','win18','delta_whole','gap_cross','pool215','pass_all']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

