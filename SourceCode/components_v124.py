"""Train only. Decompose V122 on a fixed AUC game."""
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from market_v121 import history,signals
OUT=Path('Results/V124')
def side(x):
    return np.where(x>.8,1,np.where(x<.2,-1,0))
def run():
    h=history(False)
    z=pd.read_csv('Results/V103/daily.csv').drop_duplicates('date_enc').set_index('date_enc')
    checks=pd.read_csv('Results/V123/placebo.csv')
    rows=[]
    for t in [100,150,200]:
        with np.load('outputs/v19/'+str(t)+'.npz') as ar:
            d,y,v=ar['dates'],ar['label'],ar['both']
        days,idx=np.unique(d,return_inverse=True)
        tr=h.loc[:t-2]
        x=h.loc[days]
        ref=np.sort(tr.mean4)
        def shift(a):
            return .3*((np.searchsorted(ref,a,'left')+np.searchsorted(ref,a,'right')+1)/(len(ref)+1)-1)
        old=shift(tr.mean4)
        mode=side(x.b)
        use=abs(mode)
        a=np.zeros(len(x))
        for i in [-1,1]:
            u=old[side(tr.b)==i]
            a[mode==i]=u.mean() if len(u) else 0.
        means=shift(z.loc[days,['null'+str(j) for j in range(99)]].to_numpy()).mean(axis=1)*use
        real=signals(tr,x).sync.to_numpy()*use
        part={'A':a,'B':means-a,'C':real-means}
        def auc(u):
            return roc_auc_score(y,v+u[idx])
        base=auc(np.zeros(len(x)))
        values={'':0.}
        for keys in ['A','B','C','AB','BC','AC','ABC']:
            values[keys]=auc(sum(part[k] for k in keys))-base
        np.testing.assert_allclose(values['ABC'],checks[(checks.key==t)&(checks.source=='main')].delta.iloc[0],atol=1e-12)
        phi={k:0. for k in part}
        for order in permutations('ABC'):
            prev=''
            for k in order:
                added=''.join(sorted(prev+k))
                phi[k]+=(values[added]-values[prev])/6
                prev=added
        assert abs(sum(phi.values())-values['ABC'])<1e-12
        rows.append(dict(t=t,n_down=(mode==-1).sum(),n_up=(mode==1).sum(),follow=auc(.15*mode)-base,
             reverse=auc(-.15*mode)-base,**{k:v for k,v in values.items() if k},**{'phi_'+k:v for k,v in phi.items()}))
    f=pd.DataFrame(rows).set_index('t')
    f.loc['mean']=f.mean()
    print(f.T.round(6).to_string())
    f.to_csv(OUT/'components.csv')
if __name__=='__main__':run()
