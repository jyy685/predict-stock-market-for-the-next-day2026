"""Only recalibrate Q, using a frozen history and a single snapshot."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from diagnose_v156 import branches,mix,weight,split,extend,read
from check_v157 import features,assess
OUT=Path('Results/V158')
def slope(x,y):
    x=x-x.mean()
    return np.clip(x@y/(x@x+1.e-12),-2,2)
def excess(x,v):
    q,mid,high,tail=np.quantile(x,[.25,.50,.75,.95])
    return -np.expm1(-np.maximum(0,(v-tail)/(high-q)))
def more_features():
    f,_=features()
    k=['breadth.lag'+str(i) for i in range(1,5)]
    hist=pd.concat([read(f'Results/V135/{s}.csv')[k] for s in ('Train','Validation')])
    f['past']=hist.mean(axis=1)
    return f
def correct(f,origin,days):
    tr,v=split(f,origin,days)
    m,q=branches(f,origin,days)
    w=weight(tr.span,v.span)
    x,y=np.log(tr.span.to_numpy()),tr.Q.to_numpy()
    a,b=np.log(v.span.to_numpy()),v.Q.to_numpy()
    h=slope(x,y)
    count=len(x)//10*10
    beta=slope(x[:count].reshape(-1,10).mean(1),y[:count].reshape(-1,10).mean(1))
    threshold=np.quantile(x,.90)
    out={'span':q}
    for name,g in [('full',h),('partial',h*.5),('slow',beta)]:
        out[name]=extend(y-g*x,b-g*a)
    out['tail_residual']=extend(y-h*np.maximum(0,x-threshold),b-h*np.maximum(0,a-threshold))
    out['stress_cdf']=extend(y[x>=np.quantile(x,.75)],b)
    signal=v.breadth.to_numpy()-.5
    past=v.past.to_numpy()-.5
    for tag,alpha in [('activity',excess(y,b)),('amplitude',excess(x,a))]:
        for label,d in [('neutral',0.),('signed',signal),('history',(signal+past)*.5)]:
            out[tag+'_'+label]=(1-alpha)*q+alpha*d
        out[tag+'_down']=q-alpha*np.maximum(0,-signal)
    out['blend']=(q+signal)/2
    return m,q,w,out
def build(f):
    def forecast(tag,days,origin,p,n):
        m,q,w,d=correct(f,origin,days)
        return pd.DataFrame({k:mix(m,v,w) for k,v in d.items()},index=days)
    return forecast
if __name__=='__main__':
    with threadpool_limits(1):
        z=assess(build(more_features()),OUT)
        print(z[['gain3','offset','dfrozen','validation','d18','win18','delta_whole','gap_cross','above','pool215']].round(5).to_string())

