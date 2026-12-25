"""Flat return reference from a single cross-section. No V14 required."""
from copula_v175 import pd,np,Path,rank,corr,load,metrics,threadpool_limits
D=Path('Results/V181')
KEY=['date_enc','feature013','feature011','up_lag0']
def one(g):
    assert set(g)==set(KEY) and g.date_enc.nunique()==1
    change,turn,up=g[KEY[1:]].to_numpy(float).T
    assert np.isfinite(change+turn+up).all() and np.isin(up,[-1,0,1]).all()
    X=-corr(rank(change)**2,rank(turn))
    b=up[up>=0].mean()
    valid=(up>=0)&(change!=0)&(turn!=0)
    c,t,s=[v[valid] for v in (change,turn,up)]
    flat=c[s==0].max()
    u,cnt=np.unique(c[s==0],return_counts=True)
    peak=u[cnt.argmax()]
    dist=abs(c-flat)
    flat_n=int((dist==0).sum())
    assert flat_n>=2 and len(c)>.9*len(g)
    T=rank(t)+.5
    A=-corr(rank(dist),T)
    E=-corr((rank(dist)+.5)**2,T)
    B=2*b-1
    def weighted(w):return 2*np.average(s,weights=w)-1
    h=weighted(T>.7)
    raw=-corr(rank(abs(c-peak)),T)
    true=(c>flat).astype(float)
    q=dict(V174=X,anchor=A,spread=X-A,all=A+B*(X-A),high=A+h*(X-A),
           true_sign=A+(2*true.mean()-1)*(X-A),weighted=A+weighted(T)*(X-A),
           top_half=A+weighted(T>.5)*(X-A),top_fifth=A+weighted(T>.8)*(X-A),
           low=A+weighted(T<.3)*(X-A),opposite=A-B*(X-A),flat_mode=raw+B*(X-raw),
           square=E+B*(X-E),clean=A+weighted(np.ones(len(t)))*(-corr(rank(c)**2,T)-A),
           daily=B,hot=h,add=A+B,only=B*(X-A),rank_sign=A+corr(rank(c),T)*(X-A))
    a=dict(N=len(g),used=len(c),flat=flat_n,contradiction=int(sum(true!=s)),
           mode_ok=int(peak==flat),outside=int(sum((s>0)&(c<flat))),distinct=len(np.unique(c)))
    return q,a
def run():
    rows=[];audit=[]
    for name in ['Train','Validation']:
        g=pd.read_parquet(name+'.parquet',columns=KEY)
        for i,v in g.groupby('date_enc'):
            q,a=one(v)
            rows.append(dict(day=i,**q));audit.append(dict(day=i,**a))
    x=pd.DataFrame(rows).set_index('day');u=pd.DataFrame(audit).set_index('day')
    assert np.isfinite(x).all().all() and x.index.tolist()==list(range(275))
    f,l=load()
    np.testing.assert_allclose(f.S,x.V174,atol=1e-13,rtol=0)
    np.testing.assert_allclose(f.breadth*2-1,x.daily,atol=1e-13,rtol=0)
    a=pd.read_csv('Results/V179/daily.csv',index_col=0)
    u['anchor_error']=abs(a.zero-x.anchor)
    r=metrics(x,l)
    x.to_csv(D/'signals.csv');r.to_csv(D/'scores.csv');u.to_csv(D/'audit.csv')
    print(r[['main','hand','off','farTr','far','cross','val','extTr','extVa','shift','valHigher']].round(4).to_string())
    for v in [u.iloc[:250],u.iloc[250:]]:
        print(v.sum().round(4).to_dict(),v.flat.min(),v.anchor_error.max())
if __name__=='__main__':
    with threadpool_limits(1):run()
