"""Sensitivity to row-vs-date assignment using old historical predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
from review_v131 import get,variants,history
from design_v129 import draw
from fast_v132 import subset_auc
from sklearn.metrics import roc_auc_score
OUT=Path('Results/V134')
@njit
def score_sorted(y,score,mask):
    wins=np.zeros(2)
    neg=np.zeros(2)
    pos=np.zeros(2)
    i=0
    while i<len(y):
        j=i+1
        while j<len(y) and score[i]==score[j]:j+=1
        for k in range(i,j):
            if y[k]==0:neg[mask[k]]+=.5
        for k in range(i,j):
            if y[k]==1:
                wins[mask[k]]+=neg[mask[k]]
                pos[mask[k]]+=1
        for k in range(i,j):
            if y[k]==0:neg[mask[k]]+=.5
        i=j
    return wins/(neg*pos)
def run():
    t,names=get('long_early')
    h=history()
    with np.load('outputs/v21/early.npz') as z:
        d,y,b=z['date'],z['label'],z['V19']
    p=variants(b,d,h.loc[50:],h.loc[:48])
    keep=['V122','V121','sync_all','sync_soft','V125']
    ix=draw(np.ones(225),18,512,13417)
    j=[names.index(key) for key in keep]
    rng=np.random.default_rng(13418)
    seq=np.take_along_axis(ix,rng.random(ix.shape).argsort(1),axis=1)
    def auc(a):return subset_auc(t,a)[:,j]
    base=auc(seq)
    masks={'dates':(auc(seq[:,:5]),auc(seq[:,5:]))}
    left,right=np.zeros_like(base),np.zeros_like(base)
    starts=np.r_[0,np.unique(d,return_counts=True)[1].cumsum()]
    for i,s in enumerate(ix):
        ids=np.concatenate([np.arange(starts[a],starts[a+1]) for a in s])
        mask=(rng.permutation(len(ids))>=round(.30*len(ids))).astype(np.int8)
        labels=y[ids]
        for c,key in enumerate(keep):
            v=p[key][ids]
            order=v.argsort()
            vals=score_sorted(labels[order],v[order],mask[order])
            left[i,c],right[i,c]=vals
            if i in (0,511):
                np.testing.assert_allclose(vals,[roc_auc_score(labels[mask==u],v[mask==u]) for u in [0,1]],atol=1e-12,rtol=0)
                np.testing.assert_allclose(base[i,c],roc_auc_score(labels,v),atol=1e-12,rtol=0)
    masks['rows']=(left,right)
    rows=[]
    for split,(l,r) in masks.items():
        for c,key in enumerate(keep[1:],1):
            a,b=l[:,c]-l[:,0],r[:,c]-r[:,0]
            rows.append(dict(split=split,name=key,full=(base[:,c]-base[:,0]).mean(),gain_public=a.mean(),
                 gain_private=b.mean(),p_flip=(a*b<0).mean(),win_public=(a>0).mean(),win_private=(b>0).mean(),
                 mae=np.mean(abs(a-b)),q05=np.quantile(a,.05),q95=np.quantile(a,.95)))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'split.csv',index=False)
    print(f.round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()

