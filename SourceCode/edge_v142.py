"""Decompose the sampling design and check the candidate from original rows."""
import numpy as np
import pandas as pd
from verify_v136 import ref,labels
from distance_v142 import read,OUT
from design_v129 import draw
from sklearn.metrics import roc_auc_score
def run():
    f=read('Results/V139/diversity.csv')
    t=ref('long_early')
    x=f.loc[t.days,'quiet'].to_numpy()
    win=t.den*(.5+.5*np.sign(x[:,None]-x[None,:]))
    diff=win-t.wins[0]
    def sums(m,ix):return m[ix[:,:,None],ix[:,None,:]].sum((1,2))
    def summary(ix):
        b=sums(t.den,ix)
        a=sums(diff,ix)
        w=np.diag(diff)[ix].sum(1)
        return dict(full=(a/b).mean(),ratio=a.sum()/b.sum(),diag=(w/b).mean(),
                    cross=((a-w)/b).mean(),remove_edges=(sums(diff,ix[:,1:-1])/sums(t.den,ix[:,1:-1])).mean())
    rows=[]
    ix=np.load('Results/V136/simulation.npz')['days']-50
    assert (np.diff(ix,axis=1)>=12).all()
    np.testing.assert_allclose(sums(win,ix)/sums(t.den,ix),np.load('Results/V139/draws.npz')['auc'][:,7],atol=1.e-12,rtol=0)
    z=summary(ix)
    rows.append(dict(pool=225,start=50,**z))
    count=np.bincount(ix.ravel(),minlength=225)
    pd.DataFrame(dict(day=t.days,count=count)).to_csv(OUT/'inclusion.csv',index=False)
    print(z,'counts',count[:2],np.median(count),count[-2:])
    for length in [205,215,225]:
        for start in range(226-length):
            idx=start+draw(np.ones(length),18,4096 if length>205 else 1,902+start+length)
            rows.append(dict(pool=length,start=start+50,**summary(idx)))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'edges.csv',index=False)
    print(tab.iloc[1:].groupby('pool').full.agg(['min','mean','max']))
    raw=pd.read_parquet('Validation.parquet',columns=['feature011','feature014','date_enc','label'])
    q={}
    for d,g in raw.groupby('date_enc'):
        v=g.loc[g.feature011<=g.feature011.median(),'feature014'].value_counts()
        q[d]=-(v**2).sum()/v.sum()**2
    np.testing.assert_array_equal(f.quiet.loc[250:],list(q.values()))
    a=roc_auc_score(raw.label,raw.date_enc.map(q))
    np.testing.assert_allclose(a,read('Results/V139/scores.csv').loc['quiet','validation'],rtol=0,atol=1.e-12)
    print('verified raw validation',a)
if __name__=='__main__':run()

