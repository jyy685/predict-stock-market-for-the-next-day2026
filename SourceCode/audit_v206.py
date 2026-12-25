"""Independent historical replay and negative controls for V205."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
F=Path('Results/V206')
def raw():
    cols=['date_enc','Stk_enc','feature011','feature013','up_lag0','label']
    return pd.concat([pd.read_parquet(k+'.parquet',columns=cols) for k in ['Train','Validation']]).sort_values(['date_enc','Stk_enc']).reset_index(drop=True)
def proxies(a):
    f=pd.concat([pd.read_csv(f'Results/V{k}/features.csv',index_col=0).mean4 for k in [109,115]])
    b=a.loc[a.up_lag0>=0].groupby('date_enc').up_lag0.mean()
    return f,b
def factors(g):
    # Integer half-rank binning. Stock order is independent of the previous pass.
    c=g.feature013;t=g.feature011;n=len(c)
    a=c.rank().to_numpy()-(n+1)/2
    v=t.rank().to_numpy()-(n+1)/2
    x=-np.corrcoef(a*a,v)[0,1]
    w=1/g.groupby('feature013').feature013.transform('size').to_numpy()
    bucket=((a+n/2)*20//n).astype(int)
    s=np.sign(v);s-=s.mean()
    d=np.bincount(bucket,weights=w)/np.bincount(bucket)
    return x,w,bucket,s,d[bucket]
def make(a,reps=255):
    rng=np.random.default_rng(206)
    z=np.empty((275,1+reps,2))
    x=np.empty(275)
    for i,g in a.groupby('date_enc'):
        x[i],w,idx,s,avg=factors(g)
        r=np.empty((1+reps,len(s)))
        q=np.argsort(idx);cuts=np.r_[0,np.bincount(idx).cumsum()]
        r[0]=s[q]
        for l,b in zip(cuts,cuts[1:]):
            r[1:,l:b]=rng.permuted(np.broadcast_to(r[0,l:b],(reps,b-l)),axis=1)
        assert abs(r.sum(1)).max()<1e-8
        z[i,:,0]=w.mean()+r@w[q]/len(w)
        z[i,:,1]=r@(w-avg)[q]/len(w)
    u=np.zeros_like(z)
    for ref in z[:49]:
        u+=(ref<z)+(ref<z).astype(float)+(ref==z).astype(float)
    u=(u+1)/50-1
    check=pd.read_csv('Results/V203/percentile.csv',index_col=0)
    np.testing.assert_allclose(u[:,0,:],check[['high','bin20']].values,rtol=0,atol=1e-12)
    return x,u
def pred(a,f,b,x,tag):
    with np.load('outputs/v21/'+tag+'.npz') as h:d,y,v=h['date'],h['label'],h['V19']
    t=a[a.date_enc.isin(d)]
    np.testing.assert_array_equal(t.date_enc,d)
    np.testing.assert_array_equal(t.label,y)
    use=(d>=175) if tag=='frozen' else np.ones(len(d),bool)
    d,y,v=d[use],y[use],v[use]
    end=98 if tag=='frozen' else int(d.min())-2
    assert end<=248
    g=pd.Series(v).groupby(d)
    size=g.transform('size').values
    r=(2*g.rank().values-1)/size-1
    cal=f.iloc[:end+1].to_numpy()
    sync={i: .30*((np.sign(f[i]-cal)).sum()/(len(cal)+1)) if b[i]>.8 or b[i]<.2 else 0 for i in np.unique(d)}
    m=g.transform('mean').to_numpy()+pd.Series(d).map(sync).values
    base=x[d]+(r+np.abs(r)*np.tanh(m))/np.sqrt(size-1)
    return d,y,base,x[d],r,m,1/np.sqrt(size-1)
def fast(y,score):
    order=np.argsort(score,kind='stable')
    a=y[order];p=a.sum();n=len(y)-p
    # Restore half credit at all ties (including tied stock model outputs).
    v=score[order];eq=np.flatnonzero(v[1:]==v[:-1])
    wins=float(np.flatnonzero(a).sum())-p*(p-1)*.5
    if eq.size:
        starts=eq[np.r_[True,np.diff(eq)!=1]]
        ends=eq[np.r_[np.diff(eq)!=1,True]]+2
        for l,h in zip(starts,ends):
            wins+=np.sum(a[l:h]*((h-l-1)/2-np.arange(h-l)))
    return wins/(p*n)
def run():
    a=raw();f,b=proxies(a);x,u=make(a)
    tables=[];null=[]
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early','offset_225']:
        d,y,ref,market,r,m,w=pred(a,f,b,x,tag)
        score=roc_auc_score(y,ref)
        def calc(level,q):
            return market+w*(r+level+.5*q[d])
        q=u[:,0,:].mean(1)
        full=calc(np.tanh(2*m),q)
        for k,v in [('add_blend',calc(np.tanh(m),q)),('double_blend',full),('sign_blend',calc(np.sign(m),q)),('double',calc(np.tanh(2*m),q*0))]:
            value=roc_auc_score(y,v)
            assert abs(value-fast(y,v))<1e-12
            if tag!='offset_225':
                sub='204' if k=='add_blend' else '205'
                target=pd.read_csv('Results/V'+sub+'/summary.csv',index_col=0).at[k,tag]
                assert abs(target-(value-score))<1e-11
            tables.append(dict(tag=tag,name=k,auc=value,ref=score,gain=value-score))
        if tag in ['100','150','200','validation']:
            base=market+w*(r+np.tanh(2*m))
            base_auc=roc_auc_score(y,base)
            aux=market+w*(r+abs(r)*np.tanh(m))
            for i in range(u.shape[1]):
                null.append(dict(tag=tag,rep=i,combo=fast(y,base+.5*w*u[:,i].mean(1)[d])-base_auc,
                    adjusted=fast(y,aux+.5*w*u[:,i,1][d])-score))
        print(tag,flush=True)
    t=pd.DataFrame(tables);t.to_csv(F/'audit.csv',index=False)
    print(t.pivot(index='tag',columns='name',values='gain').round(6))
    e=pd.DataFrame(null);e.to_csv(F/'placebo.csv',index=False);rows=[]
    for k,sub in [('main',e[e.tag!='validation']),('validation',e[e.tag=='validation'])]:
        for m in ['combo','adjusted']:
            z=sub.groupby('rep')[m].mean().values
            rows.append(dict(tag=k,name=m,value=z[0],count=len(z)-1,mean=z[1:].mean(),p05=np.quantile(z[1:],.05),
              p95=np.quantile(z[1:],.95),atleast=(z[1:]>=z[0]).sum()))
    y=pd.DataFrame(rows);y.to_csv(F/'controls.csv',index=False);print(y.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
