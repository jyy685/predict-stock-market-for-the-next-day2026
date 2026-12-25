"""Direction-odd comparisons, fixed stratum weights, historical days only."""
from imbalance_v165 import load,FIELDS,np,pd,threadpool_limits,Path,labels,far,auc,read,rankdata
OUT=Path('Results/V169')
PRIMARY=['end','body','eff']
def contrast(mat,y,g,m):
    n=np.bincount(g,minlength=m)
    up=np.bincount(g,y,minlength=m)
    pairs=up*(n-up)
    r=pd.DataFrame(mat).groupby(g).rank(method='average').to_numpy()-.5*(n[g,None]+1)
    a=np.zeros((m,mat.shape[1]))
    np.add.at(a,g,y[:,None]*r)
    return (2*a/np.maximum(pairs[:,None],1)).mean(0),int(sum(pairs==0))
def reflected(r,o,c,s,a,t,l):
    return np.column_stack([s*c,s*(r-o)/a,s*o/(a+abs(o)),abs(r)/(a+abs(o)),a,t,l])
def one(g):
    assert g.date_enc.nunique()==1 and 'label' not in g
    good=g[FIELDS].ne(0).all(axis=1)&g.v_missing.eq(0)&g.up_lag0.ge(0)
    x=g.loc[good]
    r,o,a,h,b,t,l,k,y=x[['v_ret','v_gap','v_range','v_pullback','v_bounce','feature011','feature014','feature012','up_lag0']].to_numpy(float).T
    nonflat=(abs(r)>1.5e-5)&(a>1.5e-5)&(abs(r)<.14999)&(abs(o)<.14999)&(a<.29999)
    valid=nonflat&(r+h>=o-2.e-5)&(r-b<=o+2.e-5)&((r>0)==(y==1))
    r,o,a,h,b,t,l,k,y=[i[valid] for i in (r,o,a,h,b,t,l,k,y)]
    assert len(y)>len(g)*.5 and len(np.unique(y))==2
    s=2*y-1;c=(b-h)/a
    v=reflected(r,o,c,s,a,t,l)
    f=reflected(-r,-o,-c,-s,a,t,l)
    np.testing.assert_array_equal(v,f)
    keys=['end','body','gap','eff','amp','turn','liq']
    def bucket(x,m):return np.floor((rankdata(x)-.5)*m/len(x)).astype(int)
    move=bucket(abs(r),10)
    audit=dict(rows=len(g),used=len(y),basic=int(sum(good)),range_ok=int(sum(nonflat)),up=int(y.sum()),error=0)
    z={}
    for name,index,m in [('all',np.zeros_like(move),1),('move',move,10),('active',2*move+bucket(t,2),20),('cap',2*move+bucket(k,2),20)]:
        a,n=contrast(v,y,index,m)
        b,_=contrast(f,1-y,index,m)
        audit[name+'_empty']=n
        audit['error']=max(audit['error'],abs(a+b).max())
        np.testing.assert_allclose(a,-b,atol=1e-13,rtol=0)
        z.update({name+'.'+k:u for k,u in zip(keys,a)})
    return z,audit
def make(split):
    days=[];audit=[]
    for d,g in load(split).groupby('date_enc'):
        a,b=one(g)
        days.append(dict(date_enc=d,**a));audit.append(dict(date_enc=d,**b))
    pd.DataFrame(audit).to_csv(OUT/(split+'_audit.csv'),index=False)
    z=pd.DataFrame(days).set_index('date_enc')
    assert np.isfinite(z).all().all()
    z.to_csv(OUT/(split+'_features.csv'))
    return z
def freeze():
    f=make('Train')
    p,n=labels('Train').to_numpy(float).T
    x=f.to_numpy()
    a=far(x[:49],p[:49],n[:49])
    z=pd.DataFrame(dict(dev=a,sign=np.where(a>=.5,1,-1)),index=f.columns)
    z['main']=z.index.isin(['move.'+k for k in PRIMARY])
    z['best']=False
    for k in ['all','move','active','cap']:
        ix=(z.dev[z.index.str.startswith(k+'.')]-.5).abs().idxmax()
        z.loc[ix,'best']=True
    z[z.main|z.best].to_csv(OUT/'lock.csv')
    for u in [50,100,150,200]:
        z[str(u)]=auc(x[u:u+50]*z.sign.to_numpy(),p[u:u+50],n[u:u+50])
    z['mean3']=z[['100','150','200']].mean(1)
    z.to_csv(OUT/'screen.csv')
    print(z[z.main|z.best].round(4).to_string(),flush=True)
def panel():
    f=pd.concat([read(OUT/(split+'_features.csv')) for split in ('Train','Validation')])
    c=read(OUT/'lock.csv')
    z=f[c.index]*c.sign
    z['equal']=z[c.index[c.main]].mean(axis=1)
    assert z.index.tolist()==list(range(275))
    return z
if __name__=='__main__':
    with threadpool_limits(1):
        freeze()
        make('Validation')
        from check_v157 import assess
        x=panel()
        z=assess(lambda tag,d,o,p,n:x.loc[d],OUT)
        print(z[['mean3','validation','delta_whole','gap_cross','above','d18','win18','pass_all']].round(5).to_string())

