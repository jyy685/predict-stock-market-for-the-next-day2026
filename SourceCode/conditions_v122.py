"""Compare conditional applications of identical four-lag network signal."""
import market_v121 as m
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def proposals(base,d,s,f):
    z=s.loc[d,'sync'].to_numpy()
    a=f.loc[d,'b'].to_numpy()
    extreme=(a<.2)|(a>.8)
    mu=pd.Series(base).groupby(d).transform('mean').to_numpy()
    return dict(V19=base,all_days=base+z,only_tail=base+z*extreme,
        only_mixed=base+z*(~extreme),uncertain=base+z/(1+mu**2),
        strong=base+z*(mu**2/(1+mu**2)))

def run():
    h=m.history()
    rows=[]
    for key,end in [('100',98),('150',148),('200',198),('offset_75',73),('offset_125',123),('offset_175',173),('frozen',98),('validation',248)]:
        with np.load('outputs/v19/'+key+'.npz') as ar:
            d,y,b=ar['dates'],ar['label'],ar['both']
        x=h.loc[np.unique(d)]
        s=m.signals(h.loc[:end],x)
        for name,p in proposals(b,d,s,x).items():
            rows.append(dict(key=key,name=name,auc=roc_auc_score(y,p),
                 sparse=np.mean([roc_auc_score(y[d%12==i],p[d%12==i]) for i in range(12)])))
    r=pd.DataFrame(rows)
    r.to_csv('Results/V122/compare.csv',index=False)
    for col in ['auc','sparse']:
        z=r.pivot(index='key',columns='name',values=col)
        print(col,z.sub(z.V19,axis=0).round(5).to_string())
if __name__=='__main__':run()
