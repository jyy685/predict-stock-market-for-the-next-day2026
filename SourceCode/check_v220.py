"""Post-submission analysis on Validation and historical Train folds."""
from audit_v218 import raw,proxies,pred,factors
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score,roc_curve,log_loss
from pathlib import Path
from threadpoolctl import threadpool_limits
D=Path('Results/V220')
def run():
    a=raw();f,b=proxies(a);x,q=factors(a)
    cfg=pd.read_csv(D/'mapping.csv',index_col=0)
    ref=pd.read_csv(D/'windows.csv',index_col=0)
    tab=[]
    for tag in ['100','150','200','validation']:
        d,y,old,X,v,m,w=pred(a,f,b,x,tag)
        with np.load('outputs/v21/'+tag+'.npz') as data:s=data['V19']
        base=pd.Series(s).groupby(d).transform('mean').values
        for name in ['smooth_X','scale50']:
            market=X+w*(q.smooth.values[d]-q.x.values[d])/4 if name=='smooth_X' else .5*X
            def score(t):return market+w*(v+np.tanh(2*t)+q.Q.values[d]/2)
            z=score(m);p=expit(cfg.at[name,'intercept']+cfg.at[name,'slope']*z)
            auc=roc_auc_score(y,p)
            assert abs(auc-ref.at[name,tag])<1e-11
            assert np.array_equal(np.lexsort((z,d)),np.lexsort((old,d)))
            g=pd.DataFrame(dict(d=d,y=y,p=p)).groupby('d')
            pos=g.y.sum();neg=g.size()-pos
            daily=np.array([roc_auc_score(t.y,t.p) for _,t in g])
            v0=roc_auc_score(y,score(base))
            tab.append(dict(tag=tag,name=name,auc=auc,no_sync=v0,sync_gain=auc-v0,daily=daily.mean(),
               mean=p.mean(),brier=((p-y)**2).mean(),loss=log_loss(y,p),within_lift=np.dot(pos*neg,daily-.5)/(pos.sum()*neg.sum())))
            if tag=='validation' and name=='smooth_X':
                fpr,tpr,_=roc_curve(y,p)
                pd.DataFrame(dict(fpr=fpr,tpr=tpr)).to_csv(D/'roc.csv.gz',index=False)
    frame=pd.DataFrame(tab);frame.to_csv(D/'validation_check.csv',index=False)
    print(frame.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()

