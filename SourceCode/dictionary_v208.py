"""Build the 84 dictionary columns strictly within each labelled historical date."""
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from numba import njit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
D=Path('Results/V208');C=Path('outputs/v208')
FEATURES=['feature%03d'%n for n in [1,2,3,7,8,9,10,11,12,13,14,15,32,65,72,100,147,180,230,300,339,342]]
LAGS=['up_lag%d'%j for j in range(5)]
LAYERS=['industry','analyst','shareholder']
NAMES=['ret','up','prev','open','low','turn','size']
KEY=['date_enc','Stk_enc','sample_id']
def R(x):
    return (rankdata(x,axis=0,method='average')-.5)/len(x)-.5
def own(g,clean=False):
    z=g.feature013.to_numpy(float)
    u=g[LAGS].to_numpy(float)
    if clean:
        u=np.where(u<0,np.nan,u)
        u=np.where(np.isnan(u),np.nanmean(u,axis=0),u)
    x=u-u.mean(0)
    ranks=R(g[FEATURES].to_numpy(float))
    f=dict(zip(FEATURES,ranks.T))
    r,t,s,o,h,l=[f['feature%03d'%k] for k in (13,11,12,1,2,3)]
    f.update({'x%d'%j:x[:,j] for j in range(5)})
    f.update(mean5=x.mean(1),path=x@np.array([4,2,1,-1,-2])/5,ro=r+o,hl_sum=h+l,hl_diff=h-l,
             rt=r*t,rs=r*s,lt=l*t,ot=o*t,x0r=x[:,0]*r,abs_r=abs(r),flat=(z==max(z[u[:,0]==0])).astype(float),
             switch=abs(np.diff(u,axis=1)).mean(1),run_up=u.prod(1),run_down=(1-u).prod(1))
    assert len(f)==42
    return f,np.column_stack([r,x[:,0],x[:,1:].mean(1),o,l,t,s])
@njit
def graph(u,v,k,w,b):
    deg=np.zeros((3,len(b)));tot=np.zeros((3,len(b),7))
    for j in range(len(u)):
        a,c,g=u[j],v[j],k[j]
        if min(a,c)<0:continue
        y=np.sqrt(float(w[j]))
        deg[g,a]+=y;deg[g,c]+=y
        for m in range(7):
            tot[g,a,m]+=y*b[c,m];tot[g,c,m]+=y*b[a,m]
    return tot,deg
def extract(g,rel,i):
    assert 'label' not in g and g.date_enc.nunique()==1 and i==g.date_enc.iat[0] and 0<=i<=274
    f,b=own(g)
    tab=rel.read_row_group(int(i),use_threads=False)
    assert (tab['date_enc'].to_numpy()==i).all()
    cat=tab['relation'].combine_chunks()
    kind=np.array([LAYERS.index(t) for t in cat.dictionary.to_pylist()],np.int8)[cat.indices.to_numpy()]
    left,right,w=[tab[k].to_numpy() for k in ['Stk_enc1','Stk_enc2','weight']]
    assert np.all(left<right) and np.all(w>0) and np.all(w[kind==0]==1)
    index=np.full(max(g.Stk_enc.max(),right.max())+1,-1,dtype=np.int32)
    index[g.Stk_enc.to_numpy()]=np.arange(len(g))
    u=index[left];v=index[right]
    tot,deg=graph(u,v,kind,w.astype('float64'),b)
    rows=[]
    for kk,layer in enumerate(LAYERS):
        d=deg[kk];a=tot[kk]/np.where(d==0,1,d)[:,None]
        # Eliminate tiny summation errors that would separate equal neighbor means.
        for typ,m in [('peer',a),('gap',b-a)]:
            r=R(np.round(m,12))
            for j,n in enumerate(NAMES):f[layer+'_'+typ+'_'+n]=r[:,j]
        valid=(kind==kk)&(u>=0)&(v>=0)
        assert np.isclose(d.sum(),2*np.sqrt(w[valid].astype(float)).sum())
        rows.append(dict(day=i,layer=layer,edges=(kind==kk).sum(),used=valid.sum(),isolates=(d==0).sum(),n=len(g)))
    out=pd.DataFrame(f)
    assert out.shape==(len(g),84) and np.isfinite(out.values).all()
    return pd.concat([g[KEY].reset_index(drop=True),out],axis=1),rows
def run():
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    frames=[];audit=[]
    for split in ['Train','Validation']:
        a=pd.read_parquet(split+'.parquet',columns=KEY+FEATURES+LAGS).sort_values(KEY[:2])
        assert not a.duplicated(KEY[:2]).any() and a.sample_id.is_unique
        for day,g in a.groupby('date_enc'):
            out,r=extract(g,rel,day)
            frames.append(out);audit.extend(r)
            if day%50==0:print(day,flush=True)
    f=pd.concat(frames,ignore_index=True)
    assert f.date_enc.unique().tolist()==list(range(275)) and len(f)==874839 and f.sample_id.is_unique
    f.to_parquet(C/'features.parquet',index=False)
    u=pd.DataFrame(audit);u.to_csv(D/'network.csv',index=False)
    print(u.groupby('layer')[['edges','used','isolates','n']].sum())
    rows=[]
    for split,x in [('train',f[f.date_enc<250]),('validation',f[f.date_enc>=250])]:
        ct=x.groupby('date_enc')[list(f.columns[3:])].nunique()
        for j,k in enumerate(f.columns[3:]):
            rows.append(dict(split=split,order=j+1,name=k,constant_days=(ct[k]==1).sum(),median_unique=ct[k].median(),minimum=x[k].min(),maximum=x[k].max()))
    pd.DataFrame(rows).to_csv(D/'columns.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()
