"""Historical AUC forecasts with explicit available reference scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from replay_v126 import NAMES, RECENT, REF, public, table
from pair_scores_v36 import forecast,draw

OUT=Path('Results/V127')
MODES=['random18','random5','gap12']
def sample(t,k,space,seed):
    return t.samples(draw(len(t.days),k,space,2048,seed))

def forecast_one(ref_scores,fit_scores,candidate_scores,observed):
    """Historical simulations -> relative AUC prediction. Reference in column zero."""
    x=np.array(ref_scores,float,copy=True)
    u=np.array(observed,float,copy=True)
    assert x.shape[1]==u.shape[1] and len(x)==len(fit_scores)==len(candidate_scores)
    assert np.isfinite(x).all() and np.isfinite(u).all()
    assert np.allclose(x[:,0],fit_scores)
    y=np.asarray(candidate_scores)-np.asarray(fit_scores)
    x[:,1:]-=x[:,[0]]
    u[:,1:]-=u[:,[0]]
    scale=np.maximum(x.std(0),1e-6)
    mu=x.mean(0)
    a=np.clip((x-mu)/scale,-2,2)
    b=np.clip((u-mu)/scale,-2,2)
    b-=a.mean(0)
    a-=a.mean(0)
    beta=np.linalg.solve(a.T@a+len(y)*.5*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return y.mean()+b@beta

def evaluate(tables,k,space,known):
    sims=np.vstack([sample(t,k,space,127010+i*10+k) for i,t in enumerate(tables)])
    pred={}
    for key,base in zip(RECENT,REF):
        j=NAMES.index(key)
        r=NAMES.index(base)
        # V121 and V122 were frozen together. V121 is excluded for both.
        refs=[r]+[i for i in range(min(j,NAMES.index('V121'))) if i!=r]
        assert j not in refs
        obs=np.column_stack([known[NAMES[i]] for i in refs])
        delta=sims[:,j]-sims[:,r]
        old=[forecast(t,obs[:,0],k,base=r)[0] for t in tables]
        v={name:np.mean([z[name][:,j] for z in old],axis=0) for name in ['tie','mean','phase','linear','half']}
        v['multi']=forecast_one(sims[:,refs],sims[:,r],sims[:,j],obs)
        v['shrink']=.5*v['multi']
        v['median']=np.full(len(obs),np.median(delta))
        pred[key]=v,np.quantile(delta,[.1,.9]),np.mean(delta>0)
    return pred

def run():
    panels=[table(str(k)) for k in [100,150,200]]+[table('validation')]
    rows=[];checks=[];duel=[]
    for h in [1,2,3,4]:
        online=h==4
        if online:
            past=panels[:3]
            target='public'
        else:
            current=panels[h]
            target=str(current.days[0])
            past=[t.subset(t.days<=current.days[0]-2) for t in panels[:h]]
            assert max(t.days.max() for t in past)<current.days.min()-1
        for mode in MODES:
            k,spacing={'random18':(18,1),'random5':(5,1),'gap12':(2 if h==3 else 4,12)}[mode]
            if online:
                truth=public().to_numpy()[None,:]
            else:
                truth=sample(current,k,spacing,127500+10*h+k)
            known={name:truth[:,i] for i,name in enumerate(NAMES[:NAMES.index('V121')])}
            result=evaluate(past,k,spacing,known)
            for key,ref in zip(RECENT,REF):
                z,limits,win=result[key]
                anchor=known[ref]
                delta=truth[:,NAMES.index(key)]-anchor
                family='stock' if key in ['V12','V21','V73'] else 'market'
                checks.append(dict(target=target,mode=mode,k=k,key=key,ref=ref,lo=limits[0],hi=limits[1],win=win,
                    coverage=np.mean((delta>=limits[0])&(delta<=limits[1]))))
                for m,p in z.items():
                    rows.append(dict(target=target,mode=mode,k=k,key=key,ref=ref,family=family,method=m,
                        estimate=np.mean(anchor+p),actual=np.mean(anchor+delta),mae=np.mean(abs(p-delta)),
                        sign=np.mean(p*delta>0),bias=np.mean(p-delta)))
            for m,v in result['V122'][0].items():
                predicted=v-result['V121'][0][m]
                actual=truth[:,-1]-truth[:,-2]
                duel.append(dict(target=target,mode=mode,k=k,method=m,
                    correct=np.mean(predicted*actual>0),ties=np.mean(predicted==0),
                    regret=np.mean(np.where(predicted*actual<0,abs(actual),np.where(predicted==0,abs(actual)/2,0.)))))
    f=pd.DataFrame(rows)
    test=f[f.target!='public']
    pub=f[f.target=='public']
    test.to_csv(OUT/'walk.csv',index=False)
    pub.to_csv(OUT/'replay.csv',index=False)
    pd.DataFrame(duel).to_csv(OUT/'duel.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'range.csv',index=False)
    summary=test.groupby(['method','mode']).mae.mean().unstack()
    summary['mean']=summary.mean(axis=1)
    for k in ['market','stock']:
        summary[k]=test[test.family==k].groupby('method').mae.mean()
    summary['duel']=pd.DataFrame(duel).query("target!='public'").groupby('method').correct.mean()
    summary.to_csv(OUT/'summary.csv')
    print(summary.round(6).to_string())
    print(pub.groupby(['method','mode']).mae.mean().unstack().round(6).to_string())
    print(pub.query("mode=='random18'").pivot(index='key',columns='method',values='estimate').round(6).to_string())
    print(pd.DataFrame(checks).query("target!='public'").groupby('mode').coverage.mean())
if __name__=='__main__':
    with threadpool_limits(1): run()

