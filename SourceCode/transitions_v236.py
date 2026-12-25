"""Point-in-time node and market descriptors, without loading labels."""
from pathlib import Path
import sys, hashlib, json
import numpy as np,pandas as pd,pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from numba import njit
from threadpoolctl import threadpool_limits
D=Path("Results/V236")
H=99
LAGS=['up_lag'+str(k) for k in range(5)]
GROUP='OSAB'
PAIRS=[(3,1),(3,2),(3,0),(1,2),(1,0),(2,0)]
def rank(x):return (rankdata(x)-.5)/len(x)
def names():
    return dict(M=[g+str(j) for g in 'M'+GROUP for j in range(5)],
        T=[g+'_'+field for g in GROUP for field in ['phi','priorphi','down_recover','prior_recover','up_hold','prior_hold']],
        **{k:[GROUP[i]+GROUP[j]+'_'+s for i,j in PAIRS for s in ('down','up')] for k in 'CPD'})
@njit
def phi(n,a,b,c):
    den=float(a)*(n-a)*b*(n-b)
    return (n*float(c)-a*float(b))/np.sqrt(den) if den>0 else 0.
@njit
def paths(x,reps,seed):
    """Rows of x ordered from today backwards. Recent reversal vs continued state."""
    np.random.seed(seed)
    n=len(x)
    z=x.copy()
    out=np.zeros((reps+1,6))
    for h in range(reps+1):
        if h:
            for j in range(5):
                np.random.shuffle(z[:,j])
        for j in range(4):
            a=b=c=0
            for i in range(n):
                a+=z[i,j];b+=z[i,j+1];c+=z[i,j]*z[i,j+1]
            out[h,int(j!=0)]+=phi(n,a,b,c)/(1 if j==0 else 3)
        for j in range(3):
            for old in [0,1]:
                a=b=c=e=0
                for i in range(n):
                    if z[i,j+1]!=old:continue
                    if z[i,j+2]!=old:
                        a+=z[i,j];b+=1
                    else:
                        c+=z[i,j];e+=1
                # zero if either conditioning cell is empty
                val=a/b-c/e if min(b,e)>0 else 0.
                out[h,2+2*old+int(j!=0)]+=val/(1 if j==0 else 2)
    return out
@njit
def edge_stats(a,b,reps,seed):
    """Four endpoint columns: down today, up today, down yesterday, up yesterday."""
    np.random.seed(seed)
    n=len(a);idx=np.arange(n)
    out=np.zeros((reps+1,6))
    ma=a.sum(axis=0);mb=b.sum(axis=0)
    for r in range(reps+1):
        if r:np.random.shuffle(idx)
        for k in range(2):
            both=forward=reverse=0
            for i in range(n):
                j=idx[i]
                both+=a[i,k]*b[j,k]
                forward+=a[i,k+2]*b[j,k]
                reverse+=a[i,k]*b[j,k+2]
            f=phi(n,ma[k+2],mb[k],forward);v=phi(n,ma[k],mb[k+2],reverse)
            out[r,k]=phi(n,ma[k],mb[k],both)
            out[r,2+k]=(f+v)/2
            out[r,4+k]=(f-v)/2
    return out
def relation(rel,day,idx):
    e=rel.read_row_group(int(day),columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
    assert 0<=day<275 and (e['date_enc'].to_numpy()==day).all() and idx.is_unique
    mode=e['relation'].combine_chunks()
    for layer in ['analyst','industry']:
        choose=mode.indices.to_numpy()==mode.dictionary.to_pylist().index(layer)
        i,j=[idx.get_indexer(e[s].to_numpy()[choose]) for s in ['Stk_enc1','Stk_enc2']]
        keep=(i>=0)&(j>=0)
        u,v=i[keep],j[keep]
        assert not np.any(u==v)
        yield u,v
def day_features(g,rel,day,reps):
    assert 'label' not in g and g.date_enc.eq(day).all()
    h=g[g[LAGS].isin([0,1]).all(axis=1)&(g.feature012!=0)].sort_values('Stk_enc')
    n=len(h)
    y=h[LAGS].to_numpy(np.int64)
    (u,v),(iu,iv)=relation(rel,day,pd.Index(h.Stk_enc))
    degree=np.bincount(np.r_[u,v],minlength=n)
    size=rank(h.feature012)
    code=(size>=.75).astype(int)+2*(rank(degree)>=.75)
    _,sector=connected_components(coo_matrix((np.ones(len(iu)),(iu,iv)),shape=(n,n)),directed=False)
    sizes=np.bincount(sector)
    assert (sizes@(sizes-1))==2*len(iu)
    meta=dict(day=day,n=n,available=len(g),ties=len(u),industry_edges=len(iu))
    M=[y.mean(axis=0)];T=[];counts=[]
    for gi in range(4):
        z=y[code==gi];m=len(z)
        M.append(z.mean(axis=0)-M[0]);meta[GROUP[gi]]=m
        T.append(paths(z,reps,236000+day*7+gi))
        for k in range(4):
            c=np.bincount(2*z[:,k+1]+z[:,k],minlength=4)
            assert c.sum()==m and c[1]-c[2]==(z[:,k]-z[:,k+1]).sum()
            counts.append(dict(day=day,group=GROUP[gi],lag=k,n=m,n00=c[0],n01=c[1],n10=c[2],n11=c[3],
                expected11=(c[2]+c[3])*(c[1]+c[3])/m))
    flips=y[:,1:3]-y[:,:2]
    ev=np.column_stack([flips[:,0]==1,flips[:,0]==-1,flips[:,1]==1,flips[:,1]==-1]).astype(np.int64)
    pieces=[]
    for z,(a,b) in enumerate(PAIRS):
        take=(code[u]==a)&(code[v]==b);back=(code[v]==a)&(code[u]==b)
        s=np.r_[u[take],v[back]];t=np.r_[v[take],u[back]]
        meta[GROUP[a]+GROUP[b]]=len(s)
        assert len(s)>0
        pieces.append(edge_stats(ev[s],ev[t],reps,237000+day*7+z))
    feats=dict(M=np.concatenate(M),T=np.hstack(T))
    for j,key in enumerate('CPD'):
        feats[key]=np.hstack([p[:,j*2:j*2+2] for p in pieces])
    # Native graph exposures for O companies, non-O firms acting as sources.
    take=(code[u]!=0)&(code[v]==0);back=(code[v]!=0)&(code[u]==0)
    s=np.r_[u[take],v[back]];t=np.r_[v[take],u[back]]
    nodes=pd.DataFrame(dict(day=day,id=h.Stk_enc.values,sample_id=h.sample_id.values,group=code,
            sector=sector,path=y@np.array([1,2,4,8,16]),size=size,degree=rank(degree),turn=rank(h.feature011),ret=rank(h.feature013)))
    for k in (0,1):
        # Source at k+1 is at risk of leaving the target's current state.
        eligible=y[s,k+1]==y[t,0]
        switched=eligible&(y[s,k]!=y[t,0])
        nodes['risk'+str(k)]=np.bincount(t[eligible],minlength=n)
        nodes['flip'+str(k)]=np.bincount(t[switched],minlength=n)
    return feats,meta,counts,nodes
def run(split):
    assert split in ['Train','Validation']
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    a=pd.read_parquet(split+'.parquet',columns=['date_enc','Stk_enc','feature011','feature012','feature013','sample_id']+LAGS)
    cols=names()
    allf={k:[] for k in cols};meta=[];counts=[];nodes=[]
    reps=H if split=='Train' else 0
    for d,g in a.groupby('date_enc'):
        assert (d<250)==(split=='Train') and 0<=d<275
        z,m,c,p=day_features(g,rel,d,reps)
        for k,v in z.items():
            assert np.isfinite(v).all() and v.shape[-1]==len(cols[k])
            allf[k].append(v)
        meta.append(m);counts.extend(c);nodes.append(p)
        if d%50==0:print(d,flush=True)
    q=pd.DataFrame(meta).set_index('day')
    assert np.array_equal(q.index,np.arange(250) if split=='Train' else np.arange(250,275))
    q.to_csv(D/(split+'_audit.csv'))
    pd.DataFrame(counts).to_csv(D/(split+'_transitions.csv'),index=False)
    pd.concat(nodes,ignore_index=True).to_parquet(D/(split+'_nodes.parquet'),index=False)
    arrays={k:np.stack(v) for k,v in allf.items()}
    np.savez_compressed(D/(split+'_null.npz'),**arrays)
    pd.DataFrame(np.column_stack([v if k=='M' else v[:,0] for k,v in arrays.items()]),index=q.index,columns=[k+'_'+c for k in cols for c in cols[k]]).to_csv(D/(split+'_daily.csv'))
    print(q.agg(['min','mean','max']).T.round(2).to_string(),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1])
