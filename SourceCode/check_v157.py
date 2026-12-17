"""Same frozen M and Q branches for every state variable."""
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from regimes_v157 import make,OUT
from diagnose_v156 import read,truth,ref,branches,mix,weight,choice,utility,split,data
from market_only_v138 import evaluate
from replay_v147 import distance
def features():
    if not (OUT/'Validation_features.csv').exists():make('Validation')
    f=data()
    u=pd.concat([read(OUT/(s+'_features.csv')) for s in ('Train','Validation')])
    np.testing.assert_allclose(f.span,u.span,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(f.Q,u.activity,rtol=0,atol=1.e-12)
    r=f.join(u.drop(columns=['mirror','span']))
    assert r.index.tolist()==list(range(275)) and np.isfinite(r.to_numpy()).all()
    return r,list(u.drop(columns='mirror'))
def contribution(s):
    t=ref('long_early')
    d=t.days
    assert np.array_equal(d,s.index)
    era=(d[:,None]>=250).astype(int)+(d[None,:]>=250).astype(int)
    mask=abs(d[:,None]-d[None,:])>=12
    den=t.den*mask
    rows=[]
    for name,a in s.items():
        v=a.to_numpy()
        delta=den*(.5+.5*np.sign(v[:,None]-v[None,:]))-t.wins[0]*mask
        r={}
        for j,k in enumerate(['train','cross','val']):
            b=era==j
            r['part_'+k]=delta[b].sum()/den.sum()
            r['gap_'+k]=delta[b].sum()/den[b].sum()
        r['median_shift']=np.median(v[d>=250])-np.median(v[d<250])
        keep=mask&(d[:,None]>=250)&(d[None,:]<250)
        r['above']=((v[:,None]>v[None,:])[keep]).mean()
        rows.append(dict(name=name,**r))
    return pd.DataFrame(rows).set_index('name')
def assess(builder,out):
    evaluate(builder,out)
    distance(out)
    z=read(out/'comparison.csv')
    z=z.join(contribution(read(out/'early.csv')))
    np.testing.assert_allclose(z[['part_train','part_cross','part_val']].sum(1),z.delta_whole,atol=1.e-12,rtol=0)
    more=[]
    for origin in [75,125,175]:
        t=ref('offset_'+str(origin))
        p,n=truth()
        d=t.days
        f=builder('offset_'+str(origin),d,origin,p,n)
        assert list(f.columns)==list(z.index)
        from lattice_v143 import auc
        z['off'+str(origin)]=auc(f.to_numpy(),p[d],n[d])-t.complete()[0]
    z['offset']=z[['off75','off125','off175']].mean(1)
    z.to_csv(out/'review.csv')
    return z
def run():
    f,cols=features()
    def forecast(tag,ds,origin,p,n):
        m,q=branches(f,origin,ds)
        a,b=split(f[cols],origin,ds)
        w=weight(a,b)
        v=pd.DataFrame(mix(m,q,w),index=ds,columns=cols)
        path=Path('Results/V154')/(tag+'.csv')
        if path.exists():np.testing.assert_allclose(v.span,read(path).interp,atol=1.e-12,rtol=0)
        return v
    z=assess(forecast,OUT)
    pp,nn=truth()
    for a,b,origin,tag in [(50,250,50,'train'),(50,275,50,'whole'),(250,275,250,'validation')]:
        ds=np.arange(a,b)
        m,q=branches(f,origin,ds)
        w=weight(*split(f[cols],origin,ds))
        u=utility(ds,m,q,pp[ds],nn[ds])
        z['hit_'+tag],z['loss_'+tag]=choice(w,u)
        z['w_'+tag]=w.mean(0)
    z.to_csv(OUT/'decision.csv')
    print(z.loc[pd.read_csv(OUT/'lock.csv').field,['mean3','offset','validation','delta_whole','gap_cross','d18','hit_whole','loss_whole']].round(5).to_string())
    print(z.nlargest(7,'delta_whole')[['mean3','offset','validation','delta_whole','gap_cross','d18','hit_whole','loss_whole']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

