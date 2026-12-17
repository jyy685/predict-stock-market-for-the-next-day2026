"""Independent state and offset factors. Choices motivated by prior historical tests."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from diagnose_v156 import branches,weight,split,utility,choice,mix,extend
from check_v157 import assess
from recenter_v158 import more_features,correct,excess
OUT=Path('Results/V159')
def learned(f,origin,days,p,n):
    fields=['span','hot','spectral','prior','shadow','liquid','activity','path']
    tr,v=split(f,origin,days)
    ds=tr.index.to_numpy()
    a,b=[tr[k].to_numpy() for k in ['mirror','Q']]
    u=utility(ds,extend(a,a),extend(b,b),p[ds],n[ds])
    h=weight(tr[fields],tr[fields])
    j=choice(h,u)[1].argmin()
    pick=weight(tr[fields],v[fields])[:,j]
    X=np.column_stack([extend(tr[k].to_numpy(),tr[k].to_numpy()) for k in fields])
    R=np.column_stack([extend(tr[k].to_numpy(),v[k].to_numpy()) for k in fields])
    model=LogisticRegression(C=.25,max_iter=1000).fit(X,u>0,sample_weight=abs(u)/np.mean(abs(u)))
    return pick,model.predict_proba(R)[:,1],fields[j]
def build(f,log):
    def forecast(tag,days,origin,p,n):
        m,q,w,d=correct(f,origin,days)
        tr,v=split(f,origin,days)
        def gate(k):return weight(tr[k],v[k])
        h=gate('hot')
        g=gate('spectral')
        rule,fit,name=learned(f,origin,days,p,n)
        log.append(dict(tag=tag,choice=name,prior=origin-2))
        gates=dict(span=w,hot=h,either=np.maximum(h,g),activity=np.maximum(h,gate('activity')),
              avg=(h+g)/2,learned=rule,logit=fit)
        down=np.maximum(.5-v.breadth.to_numpy(),0)
        q_adj=dict(raw=q,amp=d['amplitude_down'],trade=d['activity_down'],
            joint=q-np.sqrt(np.maximum(0,(q-d['amplitude_down'])*(q-d['activity_down']))),
            active=q-down*excess(np.log(tr.hot.to_numpy()),np.log(v.hot.to_numpy())))
        scores={k+'.'+s:mix(m,r,a) for k,a in gates.items() for s,r in q_adj.items() if
                k in ('span','hot','either') or s in ('raw','amp','joint')}
        return pd.DataFrame(scores,index=days)
    return forecast
def run():
    log=[]
    z=assess(build(more_features(),log),OUT)
    pd.DataFrame(log).to_csv(OUT/'choice.csv',index=False)
    print(z[['gain3','wins3','dfrozen','validation','d18','win18','delta_whole','gap_cross','pool215','pass_all']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

