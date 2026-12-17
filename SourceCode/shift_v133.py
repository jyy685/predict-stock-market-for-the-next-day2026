"""Fixed predictions and matched-length date selection counterfactuals."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from review_v131 import get
from design_v129 import draw
from fast_v132 import subset_auc
OUT=Path('Results/V133')
def run():
    t,names=get('long_early')
    j=names.index('V122')
    x=pd.DataFrame(index=names)
    for n,k in [(200,16),(225,16),(225,18)]:
        ix=draw(np.ones(n),k,8192,13317+n+k)
        a=subset_auc(t,ix)
        assert np.allclose(t.samples(ix[:4]),a[:4],atol=1e-12,rtol=0)
        x[f'd{n}_{k}']=(a-a[:,[j]]).mean(0)
    x['extend_pool']=x.d225_16-x.d200_16
    x['add_dates']=x.d225_18-x.d225_16
    late=(t.days>=250).astype(int)
    group=late[:,None]+late[None,:]
    first,last=ix[:,:,None],ix[:,None,:]
    den=t.den[first,last].sum((1,2))
    weight=np.zeros(t.den.shape)
    for a,b,c in zip(first,last,den):
        weight[a,b]+=1/(len(ix)*c)
    diff=t.wins-t.wins[[j]]
    cols=['prior','between','late']
    for i,col in enumerate(cols):
        w=weight*(group==i)
        x[col]=np.sum(diff*w,axis=(1,2))
    np.testing.assert_allclose(x[cols].sum(1),x.d225_18,atol=1e-12,rtol=0)
    rows=[]
    for d in range(50,275,25):
        keep=((t.days<d)|(t.days>=d+25))
        w=weight*keep[:,None]*keep[None,:]
        # Exact mean of each re-normalized draw, without changing the other dates.
        denom=(t.den*keep[:,None]*keep[None,:])[first,last].sum((1,2))
        w=np.zeros_like(weight)
        for a,b,c in zip(first,last,denom):w[a,b]+=1/(len(ix)*c)
        delta=np.sum(diff*(w*keep[:,None]*keep[None,:]),axis=(1,2))
        rows.extend(dict(begin=d,name=name,without=v,effect=v-x.loc[name,'d225_18']) for name,v in zip(names,delta))
    deltas=pd.DataFrame(rows)
    deltas.to_csv(OUT/'delete25.csv',index=False)
    x['without_last']=deltas[deltas.begin==250].set_index('name').without
    x['worst_drop']=deltas.groupby('name').without.min()
    x['best_drop']=deltas.groupby('name').without.max()
    x.to_csv(OUT/'parts.csv',index_label='name')
    print(x.loc[['V45','V49','V52','V55_dist52_rank21','V60_integral','sync_all','sync_soft','hybrid','V121','V125']].round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

