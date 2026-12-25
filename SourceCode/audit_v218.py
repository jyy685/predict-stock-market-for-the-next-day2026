"""Independent ranking audit via CSR products and V216 replay via raw rows."""
from dictionary_v208 import KEY,C,LAYERS,NAMES,Path,pd,np,pq,threadpool_limits
from audit_v206 import raw,proxies,pred
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from confidence_v191 import draw
F=Path('Results/V218')
def graph():
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    check=[0,100,118,249,250,274]
    extra=['feature%03d'%i for i in (1,3,11,12,13)]+['up_lag%d'%i for i in range(5)]
    src=pd.concat([pd.read_parquet(s+'.parquet',columns=KEY+extra,filters=[('date_enc','in',check)]) for s in ['Train','Validation']])
    panel=pd.read_parquet(C/'features.parquet',filters=[('date_enc','in',check)])
    rows=[]
    for i in check:
        g=src[src.date_enc==i].sort_values('Stk_enc').set_index('Stk_enc')
        v=panel[panel.date_enc==i].set_index('Stk_enc')
        assert g.sample_id.equals(v.sample_id)
        n=len(g)
        def R(x):return (pd.DataFrame(x).rank().values-.5)/n-.5
        rank=R(g[extra[:5]])
        lag=g[extra[5:]].to_numpy(float)
        lag-=lag.mean(0)
        b=np.column_stack([rank[:,4],lag[:,0],lag[:,1:].mean(axis=1),rank[:,0],rank[:,1],rank[:,2],rank[:,3]])
        df=rel.read_row_group(i).to_pandas()
        for l in LAYERS:
            sub=df[df.relation==l]
            j,k=g.index.get_indexer(sub.Stk_enc1),g.index.get_indexer(sub.Stk_enc2)
            mat=csr_matrix((np.sqrt(sub.weight.to_numpy(float)),(j,k)),shape=(n,n))
            assert mat.nnz==len(sub)
            mat=mat+mat.T
            d=mat@np.ones(n)
            avg=(mat@b)/np.where(d>0,d,1)[:,None]
            for role,m in [('peer',avg),('gap',b-avg)]:
                err=abs(v[[l+'_'+role+'_'+u for u in NAMES]].values-R(m.round(12)))
                rows.append(dict(day=i,layer=l,role=role,n=err.size,max_abs=err.max(),changed=(err>1e-12).sum()))
    g=pd.DataFrame(rows);g.to_csv(F/'graph.csv',index=False)
    print(g[['n','changed']].sum(),g.max_abs.max())
    assert g.max_abs.max()<1e-3
def factors(a):
    rows=[]
    for day,g in a.groupby('date_enc'):
        n=len(g);z=g.feature013
        p=z.rank()
        r=(p-.5)/n-.5
        t=(g.feature011.rank()-.5)/n-.5
        x=-t.corr(r**2)
        w=1/g.groupby('feature013').feature013.transform('size')
        u=(20*(2*p-1)//(2*n)).astype(int)
        s=np.sign(t);s-=s.mean()
        err=w-w.groupby(u).transform('mean')
        rows.append(dict(x=x,A=(s*err).mean(),H=w.mean()+(w*s).mean(),smooth=(t*err).mean(),day=day))
    raw=pd.DataFrame(rows).set_index('day')
    def pct(x):
        z=x.values[:,None]-x.values[:49]
        return np.sign(z).sum(axis=1)/50
    out=raw.apply(pct)
    out['Q']=(out.H+out.A)/2
    return raw.x.values,out
def replay():
    a=raw();f,b=proxies(a);x,q=factors(a)
    ref=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag')
    tab=pd.read_csv('Results/V216/summary.csv',index_col=0)
    rows=[]
    for tag in ref.index:
        d,y,s194,r,stock,m,w=pred(a,f,b,x,tag)
        base=r+w*(stock+np.tanh(2*m)+q.Q.values[d]/2)
        auc=roc_auc_score(y,base)
        assert abs(auc-ref.at[tag,'auc'])<1e-11
        for key,extra in [('weaker_X',-q.x),('smooth',q.smooth),('smooth_X',(q.smooth-q.x)/2)]:
            z=roc_auc_score(y,base+w*extra.values[d]/2)
            assert abs(z-auc-tab.at[key,tag])<1.e-11
            rows.append(dict(tag=tag,name=key,V194=ref.at[tag,'ref'],V205=auc,auc=z,vs205=z-auc,vs194=z-ref.at[tag,'ref']))
        if tag=='early':
            n=np.bincount(d);p=np.bincount(d,weights=y)
            den=np.outer(p[50:],(n-p)[50:])
    pd.DataFrame(rows).to_csv(F/'audit.csv',index=False)
    return den
def risk(den):
    with np.load('Results/V205/early.npz') as f:prev=f['double_blend']
    with np.load('Results/V216/pairs.npz') as f:v={k:f[k] for k in ['smooth_X','smooth','weaker_X']}
    rows=[];rolling=[]
    for n in [5,13,18]:
        ix=draw(np.ones(225),n,16384,202*n+275,g=12)
        def paired(z):return z[ix[:,:,None],ix[:,None,:]].sum((1,2))
        y=paired(den)
        for name,z in dict(V205=np.zeros_like(prev),**v).items():
            for ref,m in [('V194',z+prev),('V205',z),('weaker_X',z-v['weaker_X'])]:
                t=paired(m)/y
                rows.append(dict(days=n,name=name,ref=ref,mean=t.mean(),win=(t>0).mean(),p05=np.quantile(t,.05),
                    p95=np.quantile(t,.95),drop01=(t<=-.01).mean(),hit00708=(t>=.00708).mean()))
    for n in [25,50]:
        for j in range(226-n):
            s=np.s_[j:j+n,j:j+n]
            rolling.append(dict(length=n,first=j+50,**{k:z[s].sum()/den[s].sum() for k,z in v.items()}))
    t=pd.DataFrame(rows);t.to_csv(F/'draws.csv',index=False)
    b=pd.DataFrame(rolling);b.to_csv(F/'rolling.csv',index=False)
    print(t[t.days==18].round(6).to_string(index=False))
    print(b.groupby('length').smooth_X.agg(['min','max','size',lambda v:(v>0).sum()]))
if __name__=='__main__':
    with threadpool_limits(1):
        graph();risk(replay())
