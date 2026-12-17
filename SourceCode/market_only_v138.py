"""Compare removal of stock scores with the complete V122 baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from stat_v135 import auc,labels
from verify_v136 import ref,daily_draw,plan,context,SCENES,subset_auc
from review_v131 import variants,history
OUT=Path('Results/V138')
TAGS={'100':100,'150':150,'200':200,'frozen':100,'validation':250,'early':50}
def evaluate(builder,out):
    truth=pd.concat([labels(k) for k in ('Train','Validation')])
    p,n=truth.to_numpy(float).T
    rows=[]
    for tag,origin in TAGS.items():
        t=ref('long_'+tag if tag in ('validation','early') else tag)
        days=t.days
        f=builder(tag,days,origin,p,n)
        assert np.array_equal(f.index,days) and np.isfinite(f.to_numpy()).all()
        f.to_csv(out/(tag+'.csv'))
        x=f.to_numpy()
        np.testing.assert_array_equal(t.den,np.outer(p[days],(n-p)[days]))
        if tag=='early':break
        if tag=='100':z=pd.DataFrame(index=f.columns)
        assert f.columns.equals(z.index)
        ix=(days>=175) if tag=='frozen' else np.ones(len(days),bool)
        ds=days[ix]
        z[tag]=auc(x[ix],p[ds],n[ds])
        base=t.subset(ix).complete()[0]
        z['d'+tag]=z[tag]-base
        k='V122mean'
        if k in z.index:
            contrib=np.trace(t.wins[0][np.ix_(ix,ix)]-.5*t.den[np.ix_(ix,ix)])/t.den[np.ix_(ix,ix)].sum()
            rows.append(dict(tag=tag,full=base,market=z.loc[k,tag],within=contrib,
                       cross=base-z.loc[k,tag]-contrib,oracle=z.loc['oracle',tag]))
    if rows:
        part=pd.DataFrame(rows)
        print(part.round(6).to_string(index=False))
        part.to_csv(out/'stock.csv',index=False)
    assert f.columns.equals(z.index)
    z['mean3']=z[['100','150','200']].mean(axis=1)
    dv=z[['d100','d150','d200']]
    z['gain3']=dv.mean(axis=1)
    z['wins3']=(dv>0).sum(axis=1)
    h=context()
    for length,k in [(200,16),(225,18)]:
        g=t.subset(days<50+length)
        arr=[]
        for s in SCENES:
            ix=plan(g.days,h,s,k,seed=3217)
            a=daily_draw(x[:length],p[g.days],n[g.days],ix)
            b=subset_auc(g,ix)
            if s=='uniform':
                z['uniform'+str(k)]=a.mean(0)
                z['at69_'+str(k)]=(a>=.69).mean(0)
                if k==18:
                    sim=np.load('Results/V136/simulation.npz')
                    np.testing.assert_array_equal(g.days[ix],sim['days'])
                    np.testing.assert_allclose(b[:,0],sim['base'],rtol=0,atol=1e-12)
                    np.savez_compressed(out/'draws.npz',auc=a,names=f.columns.to_numpy(str))
            z['diff_'+s+str(k)]=(a-b).mean(0)
            arr.append(a-b)
        z['d'+str(k)]=np.vstack(arr).mean(0)
        z['win'+str(k)]=(np.vstack(arr)>0).mean(0)
    z['gate']=(z.gain3>=.01)&(z.dfrozen>=.01)&(z.wins3>=2)&(z.dvalidation>=-.01)&(z.d18>=.01)&(z.win18>=.6)&(z.index!='oracle')
    z.to_csv(out/'scores.csv')
    print(z[['mean3','gain3','frozen','validation','uniform18','at69_18','d18','win18','gate']].round(5).to_string())

def market(tag,days,origin,p,n):
    with np.load('outputs/v21/'+tag+'.npz') as ar:
        d,y,b,a=[ar[k] for k in ['date','label','V19','V21']]
    h=history()
    v=variants(b,d,h.loc[days],h.loc[:origin-2])
    q=v['V122']
    t=ref('long_'+tag if tag in ('validation','early') else tag)
    np.testing.assert_allclose(t.complete()[0],roc_auc_score(y,q),rtol=0,atol=1.e-12)
    r=pd.DataFrame(dict(V19mean=b,V21mean=a,V122mean=q)).groupby(d).mean()
    r['oracle']=p[days]/n[days]
    return r
if __name__=='__main__':
    with threadpool_limits(1):evaluate(market,OUT)

