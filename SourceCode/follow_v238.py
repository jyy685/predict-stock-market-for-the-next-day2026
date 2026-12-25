"""Conditional association and genuine forward predictions for turns, O stocks only."""
from rolling_v237 import SRC,Path,pd,np,threadpool_limits,sys,roc_auc_score,flips
D=Path('Results/V238')
def design(g,k,industry):
    n=len(g);risk=g['risk'+str(k)].to_numpy()
    path=g.path.to_numpy()//2
    a=np.column_stack([np.eye(16)[path],g[['size','degree','turn','ret']].values,np.log(risk)])
    raw=g['flip'+str(k)].values/risk
    z=np.column_stack([a,raw])
    if industry:
        _,j,counts=np.unique(g.sector.values,return_counts=True,return_inverse=True)
        means=np.zeros((len(counts),z.shape[1]))
        np.add.at(means,j,z)
        z=z-means[j]/counts[j,None]
        base=len(counts)
    else:base=0
    X=z[:,:-1];v=z[:,-1]
    coef,_,r,_=np.linalg.lstsq(X,v,rcond=1e-9)
    residual=v-X@coef
    return np.column_stack([np.ones(n),a]),residual,X,base,n-base-r
def load(split):
    assert split in ['Train','Validation']
    a=pd.read_parquet(SRC/(split+'_nodes.parquet'))
    b=pd.read_parquet(split+'.parquet',columns=['sample_id','date_enc','Stk_enc','label']).set_index('sample_id')
    y=b.loc[a.sample_id]
    np.testing.assert_array_equal(a.id,y.Stk_enc);np.testing.assert_array_equal(a.day,y.date_enc)
    assert np.isin(y.label,[0,1]).all()
    a['target']=(y.label.to_numpy()!=a.path.values%2).astype(float)
    a['direction']=np.where(a.path%2==1,'down','up')
    return a[a.group==0]
def analyze(a):
    data={};rows=[]
    for (day,side),sub in a.groupby(['day','direction']):
        for k in (0,1):
            for industry,common in [(False,False),(True,False),(True,True)]:
                g=sub[(sub['risk'+str(k)]>=5)&((not common)|(sub['risk'+str(1-k)]>=5))]
                if not len(g):continue
                key=(k,industry,common,side)
                X,r,U,base,df=design(g,k,industry)
                y=g.target.to_numpy()
                if not common:
                    w=np.column_stack([X,r])
                    data.setdefault(key,{})[day]=(w,y,w.T@w,w.T@y)
                if df<10:continue
                if industry:
                    # This projection of y is only used in the descriptive partial correlation.
                    z=y-g.groupby('sector').target.transform('mean').values
                else:z=y
                e=z-U@np.linalg.lstsq(U,z,rcond=1e-9)[0]
                norm=np.linalg.norm(e)*np.linalg.norm(r)
                if norm<1e-9:continue
                rows.append(dict(day=day,side=side,lag=k,industry=industry,common=common,n=len(g),df=df,partial=(r@e)/norm))
    return data,pd.DataFrame(rows)
def forward(data,validation):
    out=[]
    for (k,ind,common,side),g in data.items():
        for start in ([250] if validation else range(100,250,25)):
            tr=[d for d in g if d<start-5];end=max(tr)
            assert end<=244
            n=sum(len(g[d][1]) for d in tr)
            xx=sum(g[d][2] for d in tr)/n
            xy=sum(g[d][3] for d in tr)/n
            Z=xx+np.diag(np.r_[0.,np.full(len(xy)-1,.001)])
            small=np.linalg.solve(Z[:-1,:-1],xy[:-1])
            full=np.linalg.solve(Z,xy)
            for d in range(start,start+25):
                if d not in g:continue
                w,y,_,_=g[d];s=w[:,:-1]@small;v=w@full
                def auc(a):return roc_auc_score(y,a) if 0<y.sum()<len(y) else np.nan
                base=((s.clip(0,1)-y)**2).mean();loss=((v.clip(0,1)-y)**2).mean()
                out.append(dict(lag=k,industry=ind,side=side,day=d,fit_last=end,n=len(y),base=base,loss=loss,gain=base-loss,auc0=auc(s),auc=auc(v),delta_auc=auc(v)-auc(s),coef=full[-1]))
    return pd.DataFrame(out)
def run(validation):
    split='Validation' if validation else 'Train'
    a=load('Train')
    if validation:a=pd.concat((a,load('Validation')),ignore_index=True)
    data,r=analyze(a)
    r=r[r.day>=(250 if validation else 100)]
    r.to_csv(D/(split+'_association.csv'),index=False)
    results=[]
    for key,g in r.groupby(['lag','industry','common']):
        p=g.pivot(index='day',columns='side',values='partial').dropna()
        z=p.mean(axis=1)
        item=dict(lag=key[0],industry=key[1],common=key[2],days=len(z),down=p.down.mean(),up=p.up.mean(),mean=z.mean(),median=z.median(),positive=(z>0).mean(),universe=len(a[a.day>=(250 if validation else 100)]),rows=g.n.sum())
        if not validation:
            byblock=z.groupby((z.index-100)//10).sum().reindex(range(15),fill_value=0)
            item['p_follow']=flips(byblock.values,1)
        results.append(item)
    t=pd.DataFrame(results);t.to_csv(D/(split+'_summary.csv'),index=False)
    print(t.round(5).to_string(index=False),flush=True)
    out=forward(data,validation)
    out.to_csv(D/(split+'_forward.csv'),index=False)
    tab=out.groupby(['lag','industry'])[['base','loss','gain','auc0','auc','delta_auc']].mean()
    tab.to_csv(D/(split+'_scores.csv'))
    print(tab.round(7).to_string())
if __name__=='__main__':
    assert sys.argv[1] in ['Train','Validation']
    with threadpool_limits(1):run(sys.argv[1]=='Validation')
