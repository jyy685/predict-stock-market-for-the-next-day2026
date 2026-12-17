"""Train-only matched financial condition pairs as a market state."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
OUT=Path('Results/V76')
T=['feature323','feature195','feature072','feature163']
S=['feature269','feature012']
L=[f'up_lag{i}' for i in range(5)]
K=['breadth','distance','prior','persist']
SEED=2026121676
R=199

def anchor():
    z=pd.read_parquet('Train.parquet',columns=['Stk_enc']+S+T,filters=[('date_enc','=',0)]).set_index('Stk_enc').sort_index()
    assert z.index.is_unique
    rel=pq.ParquetFile('Relation.parquet').read_row_group(0,columns=['date_enc','Stk_enc1','Stk_enc2','relation']).to_pandas()
    assert rel.date_enc.eq(0).all()
    rel=rel[rel.relation=='industry']
    i,j=[z.index.get_indexer(rel[k]) for k in ['Stk_enc1','Stk_enc2']]
    assert min(i.min(),j.min())>=0
    m,s=connected_components(csr_matrix((np.ones(len(i)),(i,j)),shape=(len(z),len(z))),directed=False)
    assert np.bincount(s)@(np.bincount(s)-1)==2*len(i)
    valid=z.ne(0).all(axis=1)&z.notna().all(axis=1)
    z=z[valid].copy()
    s=s[valid]
    size=(z[S].rank().to_numpy()-.5)/len(z)
    bucket=(20*size[:,0]).astype(int)
    ranks=z[T].groupby(bucket).rank(pct=True).to_numpy()*[1,-1,-1,-1]
    # Greedy matching on globally nearest available pairs within each industry.
    a,b=np.triu_indices(len(z),1)
    ix=(s[a]==s[b])
    a,b=a[ix],b[ix]
    dist=np.linalg.norm(size[a]-size[b],axis=1)
    taken=np.zeros(len(z),bool)
    pairs=[]
    for k in np.argsort(dist,kind='stable'):
        u,v=a[k],b[k]
        if not (taken[u] or taken[v]):
            pairs.append((u,v))
            taken[u]=taken[v]=True
    u,v=np.array(pairs).T
    assert np.unique(np.r_[u,v]).size==len(u)*2
    diff=ranks[u]-ranks[v]
    pair=pd.DataFrame(dict(first=z.index[u],second=z.index[v],sector=s[u],asset_gap=size[u,0]-size[v,0],
                           cap_gap=size[u,1]-size[v,1],pressure=diff.mean(1)))
    for k,c in enumerate(T):pair[c]=diff[:,k]
    pair.to_csv(OUT/'pairs.csv',index=False)
    print('valid',len(z),'pairs',len(u),'industries',pair.sector.nunique(),pair[['asset_gap','cap_gap']].abs().median())
    return pair

def inputs(pair):
    raw=pd.read_parquet('Train.parquet',columns=['Stk_enc','date_enc','label']+L)
    assert not raw.duplicated(['date_enc','Stk_enc']).any() and raw.label.isin([0,1]).all()
    y=raw.groupby('date_enc').label.agg(['sum','size','mean'])
    np.testing.assert_array_equal(y.index,np.arange(250))
    rng=np.random.default_rng(SEED)
    w=pair.pressure.to_numpy()
    weights=np.column_stack([w,pair[T].to_numpy(),w[:,None]*rng.choice([-1,1],(len(pair),R))])
    rows=[]
    for day,g in raw.drop(columns='label').groupby('date_enc'):
        t=g.set_index('Stk_enc')[L]
        z=t.to_numpy(float)
        a,b=[t.reindex(pair[k],fill_value=-1).to_numpy(float) for k in ['first','second']]
        ix=(a>=0).all(1)&(b>=0).all(1)
        gaps=(a-b)*ix[:,None]
        net=gaps[:,0]-gaps[:,1:].mean(1)
        signals=net@weights/(ix@abs(weights))
        trend=gaps.T@w/(ix@abs(w))
        np.testing.assert_allclose(trend[0]-trend[1:].mean(),signals[0],atol=1e-12)
        br=(z==1).sum(0)/(z>=0).sum(0)
        p=[]
        for now,prev in zip(z.T[:-1],z.T[1:]):
            p.append(now[(prev==1)&(now>=0)].mean()-now[(prev==0)&(now>=0)].mean())
        vals=dict(date_enc=day,n_pairs=ix.sum(),breadth=br[0],distance=abs(br[0]-.5),prior=br[1:].mean(),
                  persist=np.mean(p),today=trend[0],history=trend[1:].mean())
        names=['pressure',*T,*[f'null{i}' for i in range(R)]]
        rows.append(dict(vals,**dict(zip(names,signals,strict=True))))
    df=pd.DataFrame(rows).set_index('date_enc')
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(OUT/'features.csv')
    return df,y

def fit(x,y,a,b,idx):
    c=x[K].to_numpy()
    c=(c-c[:a].mean(0))/c[:a].std(0)
    y0=y[:a]-y[:a].mean()
    c0=c[:a]
    z=x.iloc[:,5:].to_numpy()
    z=(z-z[:a].mean(0))/z[:a].std(0)
    co=np.linalg.solve(c0.T@c0+a*np.eye(c.shape[1]),c0.T@y0)
    v=np.linalg.solve(c0.T@c0+a*np.eye(c.shape[1]),c0.T@z[:a])
    r=z-c@v
    coef=(r[:a].T@y0)/((z[:a]*r[:a]).sum(0)+a)
    base=c[idx]@co
    names=x.columns[5:].tolist()
    assert names[:3]==['today','history','pressure'] and b==idx[0] and a<=b-1
    pred=dict(control=base)
    slopes=z[:a].T@y0/(2*a)
    for k,f in enumerate(names):
        pred['raw_'+f]=z[idx,k]
        pred['plus_'+f]=base+coef[k]*r[idx,k]
        if not f.startswith('null'):
            pred['learn_'+f]=slopes[k]*z[idx,k]
    # Direct solve confirms Frisch-Waugh formula with same penalty.
    az=np.column_stack([c,z[:,2]])
    beta=np.linalg.solve(az[:a].T@az[:a]+a*np.eye(az.shape[1]),az[:a].T@y0)
    np.testing.assert_allclose(pred['plus_pressure'],az[idx]@beta,atol=1e-11)
    return pd.DataFrame(pred,index=idx),slopes[2],coef[2]

def evaluate(p,g):
    n,y=g['size'].to_numpy(float),g['sum'].to_numpy(float)
    w=np.outer(y,n-y)
    i,j=np.triu_indices(len(n),1)
    xx=p.values.T
    signs=np.sign(xx[:,i]-xx[:,j])
    def score(z):return .5+.5*signs@((w[i,j]-w[j,i])*z[i,j])
    far=abs(np.subtract.outer(np.arange(len(n)),np.arange(len(n))))>=12
    sparse=np.zeros_like(w)
    for h in range(12):
        ids=np.arange(h,len(n),12)
        k=np.ix_(ids,ids)
        sparse[k]=1/(w[k].sum()*12)
    auc=score(np.ones_like(w)/w.sum())
    df=pd.DataFrame(dict(name=p.columns,auc=auc,far=score(far/w[far].sum()),fixed12=score(sparse)))
    for f in ['raw_pressure','plus_pressure','control']:
        expected=roc_auc_score(np.tile([1,0],len(y)),np.repeat(p[f],2),sample_weight=np.column_stack([y,n-y]).ravel())
        np.testing.assert_allclose(auc[p.columns.get_loc(f)],expected,rtol=0,atol=1e-12)
    df['gain']=auc-auc[0]
    return df

def run():
    x,y=inputs(anchor())
    rows,days=[],[]
    for start in [100,150,200,75,125,175,0]:
        idx=np.arange(start,start+50) if start else np.arange(150,250)
        a=start-1 if start else 99
        p,r,l=fit(x,y['mean'].to_numpy(),a,idx[0],idx)
        result=evaluate(p,y.loc[idx])
        rows.append(result.assign(start=start,slope=r,partial=l))
        days.append(p.loc[:,~p.columns.str.contains('null')].assign(start=start,fit_end=a-1))
    pd.concat(days).to_csv(OUT/'daily.csv',index_label='date_enc')
    df=pd.concat(rows)
    df.to_csv(OUT/'folds.csv',index=False)
    s=df[df.start.isin([100,150,200])].groupby('name')[['auc','gain','far','fixed12']].mean()
    for k,v in dict(shift=[75,125,175],frozen=[0]).items():
        u=df[df.start.isin(v)].groupby('name').auc.mean()
        s[k]=u
        s[k+'_gain']=u-u['control']
    for k in [100,150,200]:
        s[str(k)]=df[df.start==k].set_index('name').auc
    for group in ['raw','plus']:
        fake=s.loc[s.index.str.startswith(group+'_null'),'auc'].values
        ix=s.index.str.startswith(group+'_')
        s.loc[ix,'beats']=(s.loc[ix,'auc'].values[:,None]>fake).sum(1)
    s.to_csv(OUT/'summary.csv')
    print(s[~s.index.str.contains('null')].round(5).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1):run()

