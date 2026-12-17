"""V59. Test unique links from a local shock source to a different industry."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT=Path('Results/V59')
SEED=2026121659
R=199
LAGS=[f'up_lag{i}' for i in range(5)]
COLS=['date_enc','Stk_enc','feature013','feature012',*LAGS,'label']
CAP=np.array([.20,.20,.15,1.])
KEY=['size','degree','response','history']
GROUPS=['unique','multiple']


def graph(df,edges):
    assert df.Stk_enc.is_unique and df.date_enc.nunique()==1
    assert np.all(edges['date_enc'].to_numpy()==df.date_enc.iloc[0])
    cat=edges['relation'].combine_chunks()
    names=cat.dictionary.to_pylist()
    ind,ana=[cat.indices.to_numpy()==names.index(k) for k in ('industry','analyst')]
    idx=pd.Index(df.Stk_enc)
    i,j=[idx.get_indexer(edges[k].to_numpy()) for k in ['Stk_enc1','Stk_enc2']]
    assert i.min()>=0 and j.min()>=0 and np.all(i!=j)
    n=len(df)
    g=csr_matrix((np.ones(ind.sum()),(i[ind],j[ind])),shape=(n,n))
    count,sector=connected_components(g,directed=False)
    pop=np.bincount(sector)
    assert pop@(pop-1)==2*ind.sum() and np.all(g.data==1)
    a,b=np.r_[i[ana],j[ana]],np.r_[j[ana],i[ana]]
    adjacent=np.zeros((n,n),bool)
    adjacent[a,b]=True
    assert adjacent.sum()==len(a)
    return sector,pop,adjacent,a,b,i[ind],j[ind]


def exposures(df,edges):
    sector,pop,adj,a,b,i,j=graph(df,edges)
    n=len(df)
    rtn=rankdata(df.feature013)/n
    x=rtn-(np.bincount(sector,weights=rtn)/pop)[sector]
    eligible=pop[sector]>=10
    shocks=eligible & (abs(x)>=np.quantile(abs(x[eligible]),.90))
    active=shocks[a] & (sector[a]!=sector[b])
    src,dst=a[active],b[active]
    keys=src*len(pop)+sector[dst]
    freq=np.bincount(keys)[keys]
    unique=freq==1
    deg=adj.sum(1)
    lag=df[LAGS].to_numpy(int)
    visible=(deg>0)&(lag.min(1)>=0)
    q=np.zeros(n)
    q[deg>0]=rankdata(deg[deg>0])/(deg>0).sum()
    controls=np.column_stack([rankdata(df.feature012)/n,q,rtn,lag[:,2:].sum(1)])
    ok=visible[i]&visible[j]&(lag[i,0]==lag[j,0])
    i,j=i[ok],j[ok]
    delta=abs(controls[i]-controls[j])/CAP
    good=delta.max(1)<=1+1e-12
    i,j=i[good],j[good]
    dist=np.linalg.norm(delta[good],axis=1)
    ordered=np.lexsort((np.r_[j,i],np.r_[dist,dist],np.r_[i,j]))
    v,w=np.r_[i,j][ordered],np.r_[j,i][ordered]
    start=np.searchsorted(v,np.arange(n+1))
    loc=start[dst]
    ctrl=np.full(len(src),-1)
    while True:
        ids=np.flatnonzero((ctrl<0)&(loc<start[dst+1]))
        if not len(ids):break
        peer=w[loc[ids]]
        good=~adj[src[ids],peer]
        ctrl[ids[good]]=peer[good]
        loc[ids]+=1
    keep=ctrl>=0
    assert np.all(sector[dst[keep]]==sector[ctrl[keep]])
    assert np.all(lag[dst[keep],0]==lag[ctrl[keep],0])
    assert not adj[src[keep],ctrl[keep]].any()
    assert (abs(controls[dst[keep]]-controls[ctrl[keep]])<=CAP+1e-10).all()
    assert np.all(adj[src,dst]) and np.all(sector[src]!=sector[dst])
    assert not shocks[~eligible].any()
    return sector,src,dst,ctrl,unique,visible,np.sign(x),controls,shocks.sum()


def avg_by_source(source,diff):
    freq=np.bincount(source)
    w=1/freq[source]/np.count_nonzero(freq)
    return float(w@diff)


def daily(df,edges,anchor):
    # Only the evaluation step sees next-day labels. Reverse outcome is lag1.
    t=int(df.date_enc.iloc[0])
    sector,src,dst,ctrl,unique,visible,sign,controls,nshocks=exposures(df.drop(columns='label'),edges)
    if anchor is None:
        anchor=pd.Series(sector,index=df.Stk_enc)
    identity=anchor.reindex(df.Stk_enc).fillna(-1).astype(int).to_numpy()
    y=df.label.to_numpy(float)
    prev=df.up_lag1.to_numpy(float)
    rng=np.random.default_rng(SEED+t)
    flip=2*rng.integers(0,2,(R,len(df)),dtype=np.int8)-1
    rows=[]
    exclude=[]
    for name,mask in zip(GROUPS,[unique,~unique]):
        fit=mask & (ctrl>=0)
        a,b,c=src[fit],dst[fit],ctrl[fit]
        assert len(a)>0
        sources,sid,freq=np.unique(a,return_inverse=True,return_counts=True)
        s=sign[a]
        diff=s*(y[b]-y[c])
        reverse=s*(prev[b]-prev[c])
        def bysrc(u):
            return np.bincount(sid,weights=u)/freq
        d=bysrc(diff)
        inv=bysrc(reverse)
        fake=flip[:,sources]@d/len(d)
        w=1/freq[sid]/len(sources)
        assert abs(d.mean()-w@diff)<1e-12
        row=dict(day=t,kind=name,sources_total=nshocks,cross_edges=mask.sum(),
                 candidates=(mask&visible[dst]).sum(),pairs=len(a),sources=len(sources),
                 targets=len(np.unique(b)),controls=len(np.unique(c)),positive_pairs=(s>0).sum(),
                 next_effect=d.mean(),previous_effect=inv.mean(),
                 next_up=bysrc(y[b]).mean(),control_up=bysrc(y[c]).mean(),
                 different=w@abs(diff),distance=w@np.linalg.norm((controls[b]-controls[c])/CAP,axis=1),
                 retained_day0=w@(identity[b]>=0))
        for k,z in enumerate(KEY):
            error=controls[b,k]-controls[c,k]
            row[z+'_abs']=w@abs(error)
            row[z+'_signed']=w@(s*error)
        for j,val in enumerate(fake):
            row['fake_'+str(j)]=val
        rows.append(row)
        if name=='unique':
            for group in np.unique(identity[b]):
                take=identity[b]!=group
                exclude.append(dict(day=t,reference_group=int(group),removed=int((~take).sum()),
                                    without=avg_by_source(a[take],diff[take])))
    return anchor,rows,exclude


def compute():
    raw=pq.ParquetFile('Train.parquet')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    a=None
    rows=[]
    leave=[]
    for t in range(250):
        frame=raw.read_row_group(t,columns=COLS,use_threads=False).to_pandas().sort_values('Stk_enc')
        assert frame.date_enc.iloc[0]==t and frame.label.isin([0,1]).all()
        edges=rel.read_row_group(t,columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
        a,r,l=daily(frame,edges,a)
        rows.extend(r)
        leave.extend(l)
        if t%50==49:print(t+1,'days checked',flush=True)
    table=pd.DataFrame(rows)
    tests=[f'fake_{i}' for i in range(R)]
    table[['day','kind',*tests]].to_csv(OUT/'placebo.csv',index=False,float_format='%.12g')
    table.drop(columns=tests).to_csv(OUT/'daily.csv',index=False,float_format='%.12g')
    pd.DataFrame(leave).to_csv(OUT/'leave_day.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        compute()

