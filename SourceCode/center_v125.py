"""Historical follow-up to the conditional decomposition."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from market_v121 import history,signals
from components_v124 import side
def run():
    h=history()
    rows=[]
    folds=[('main',str(i),i-2) for i in (100,150,200)]+[('offset','offset_'+str(i),i-2) for i in (75,125,175)]
    for group,k,end in folds+[('frozen','frozen',98),('validation','validation',248)]:
        with np.load('outputs/v19/'+k+'.npz') as ar:
            d,y,v=ar['dates'],ar['label'],ar['both']
        days,idx=np.unique(d,return_inverse=True)
        tr=h.loc[:end]
        x=h.loc[days]
        ref=np.sort(tr.mean4)
        old=.3*((np.searchsorted(ref,tr.mean4,'left')+np.searchsorted(ref,tr.mean4,'right')+1)/(len(ref)+1)-1)
        mode=side(x.b)
        a=np.zeros(len(days))
        for i in [-1,1]:
            u=old[side(tr.b)==i]
            a[mode==i]=u.mean() if len(u) else 0
        z=signals(tr,x).sync.to_numpy()*abs(mode)
        rates=np.bincount(idx,weights=y)/np.bincount(idx)
        keep=(mode!=0)&(side(rates)!=0)
        target=side(rates)[keep]>0
        for name,u in dict(V19=0*z,V122=z,level=a,centered=z-a,reverse=-.15*mode).items():
            p=v+u[idx]
            mu=np.bincount(idx,weights=p)/np.bincount(idx)
            rows.append(dict(group=group,key=k,name=name,auc=roc_auc_score(y,p),
                sparse=np.mean([roc_auc_score(y[d%12==i],p[d%12==i]) for i in range(12)]),
                ups=target.sum(),downs=(~target).sum(),
                direction=roc_auc_score(target,mu[keep]) if 0<target.sum()<len(target) else np.nan))
    t=pd.DataFrame(rows)
    t.to_csv('Results/V125/summary.csv',index=False)
    for j in ['auc','sparse']:
        q=t.pivot(index='key',columns='name',values=j)
        print(q.sub(q.V19,axis=0).round(6).to_string())
    print(t.pivot(index=['key','ups','downs'],columns='name',values='direction').round(4).to_string())
if __name__=='__main__':run()
