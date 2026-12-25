"""Company parts of the proposed dictionary. Train and Validation only."""
from pathlib import Path
from scipy.stats import rankdata
from scipy.special import ndtri
from extremes_v197 import np,pd,Study,setup,tags,threadpool_limits,roc_auc_score
D=Path('Results/V212')
cols=['feature%03d'%k for k in (1,2,3,7,8,9,10,11,12,13,14,15,32,65,72,100,147,180,230,300,339,342)]
lags=['up_lag%d'%k for k in range(5)]
def neg(a,b):
    return -np.corrcoef(a,b)[0,1]
def signals(a):
    c=a[['feature001','feature002','feature003','feature011','feature013']].to_numpy(float)
    o,h,l,t,r=((rankdata(c,axis=0)-.5)/len(c)-.5).T
    z=c[:,4]
    u=a[lags].to_numpy(float)
    assert np.isin(u,[-1,0,1]).all()
    def path(v,w):
        x=v-v.mean(axis=0)
        return neg(x@np.array([4,2,1,-1,-2])/5,w)
    def run(v):
        return np.mean(v.prod(axis=1)-(1-v).prod(axis=1))
    ok=np.all(u>=0,axis=1)
    return dict(path=path(u,t),path_clean=path(u[ok],t[ok]),run=run(u),run_clean=run(u[ok]),
        ro=neg((r+o)**2,t),hl_sum=neg((h+l)**2,t),hl_diff=neg(h-l,t),
        G=abs(o[t>.25]).mean()-abs(o[t<-.25]).mean(),T=np.mean(np.clip(z,-4,4)**3),
        S=neg(r*r,t),invalid=int((u<0).sum()),rows=len(a))
def build():
    raw=[];rows=[]
    for part in ['Train','Validation']:
        f=pd.read_parquet(part+'.parquet',columns=['Stk_enc','date_enc']+cols+lags)
        prev=None
        for i,g in f.groupby('date_enc'):
            assert g.Stk_enc.is_unique
            assert np.isfinite(g[cols].to_numpy()).all()
            raw.append(dict(day=i,part=part,**signals(g)))
            current=g.set_index('Stk_enc')[cols].sort_index()
            share=(current==0).mean().to_numpy()
            unique=current.nunique().to_numpy()
            if prev is not None:
                both=prev.index.intersection(current.index)
                before=rankdata(prev.loc[both].values,axis=0)
                after=rankdata(current.loc[both].values,axis=0)
                changed=np.mean(before!=after,axis=0)
                drift=np.mean(abs(before-after),axis=0)/len(both)
                for k,s,d,v,r in zip(cols,share,unique,changed,drift):
                    rows.append(dict(part=part,day=i,col=k,shared=len(both),zero=s,distinct=d,rank_change=v,rank_drift=r))
            prev=current
        del f
    a=pd.DataFrame(raw).set_index('day')
    assert list(a.index)==list(range(275))
    assert a.groupby('part').invalid.sum().to_dict()==dict(Train=3690,Validation=182)
    def norm(v):
        return ndtri((np.searchsorted(np.sort(v.iloc[:49]),v,side='left')+.5)/50)
    a['joint']=-norm(a.G)+.75*norm(a['T'])+.25*norm(a.run)
    a.to_csv(D/'signals.csv')
    df=pd.DataFrame(rows);df.to_csv(D/'rank_history.csv',index=False)
    summary=df.groupby(['part','col']).agg(n=('day','size'),zero=('zero','mean'),distinct=('distinct','median'),
        median_change=('rank_change','median'),mean_drift=('rank_drift','mean'),
        any_change=('rank_change',lambda x:(x>0).sum()),big=('rank_change',lambda x:(x>.1).sum()))
    summary.to_csv(D/'rank_summary.csv')
    print(summary.loc['Train'].round(4).to_string(),flush=True)
    return a
def pct(v):
    a=np.sort(v.iloc[:49])
    return (np.searchsorted(a,v,'left')+np.searchsorted(a,v,'right')+1)/50-1
def run():
    a=build()
    z=a[['path','path_clean','run','run_clean','ro','hl_sum','hl_diff','joint']].apply(pct)
    data=setup()
    np.testing.assert_allclose(a.S,data[0].x,rtol=0,atol=1e-13)
    check=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag')
    q=pd.read_csv('Results/V203/percentile.csv',index_col=0).blend
    rows=[];byblock=[]
    for tag in tags+['offset_225']:
        h=Study(tag,data)
        center=h.M/(1+h.M*h.M)+q.loc[h.d].values/4
        ref=h.compute(center,h.r,True)
        base=h.check_value+ref.sum()/h.den.sum()
        assert abs(base-check.loc[tag,'auc'])<1e-11
        for name,v in z.loc[h.d].items():
            delta=h.compute(center+v.values/4,h.r,tag in ['validation','100'])-ref
            assert not np.any(np.diag(delta))
            met=h.report(delta);met['baseline']=base
            rows.append(dict(tag=tag,name=name,**met))
            if tag=='early':
                for t in range(50,250,25):
                    keep=(h.d<t)|(h.d>=t+25)
                    m=h.m['eval']&keep[:,None]&keep[None,:]
                    byblock.append(dict(name=name,omit=t,gain=delta[m].sum()/h.den[m].sum()))
        print(tag,flush=True)
    f=pd.DataFrame(rows)
    f.to_csv(D/'windows.csv',index=False)
    j=pd.DataFrame(byblock);j.to_csv(D/'omit.csv',index=False)
    p=f.pivot(index='name',columns='tag',values='gain')
    p['main']=p[['100','150','200']].mean(axis=1)
    p['offset']=p[['offset_75','offset_125','offset_175']].mean(axis=1)
    p=p.join(f[f.tag=='early'].set_index('name')[['eval','cross','opp','ordinary']])
    p['omit_min']=j.groupby('name').gain.min()
    p.to_csv(D/'summary.csv')
    print(p.round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
