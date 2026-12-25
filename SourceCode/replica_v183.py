"""Independent rank implementation and leave-10%-of-stocks-out sensitivity."""
from stress_v183 import D,inputs,pd,np,roc_auc_score,threadpool_limits
from scipy.stats import rankdata
def recalc(c,t,b):
    # Arrays have shape (replicates, stocks).
    def r(x):return rankdata(x,axis=1)-(x.shape[1]+1)/2
    def cor(x,y):
        a=x-x.mean(axis=1,keepdims=True);b=y-y.mean(axis=1,keepdims=True)
        return -(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    base=cor(r(c)**2,r(t));B=np.where(b<0,0,2*b-1).sum(1)/(b>=0).sum(1)
    out={'V174':base};switch={}
    for label in ['all','flat_mode','two_fields']:
        vals=[];changed=[]
        for u,v,w in zip(c,t,b):
            keep=(u!=0)&(v!=0)
            if label!='two_fields':keep&=w>=0
            f=u[keep&(w==0)].max()
            if label=='all':m=f
            else:
                sub=u[keep] if label=='two_fields' else u[keep&(w==0)]
                uniq,count=np.unique(sub,return_counts=True)
                m=uniq[count.argmax()]
            vals.append(m);changed.append(m!=f)
        switch[label]=np.array(changed)
        valid=(c!=0)&(t!=0)
        if label!='two_fields':valid&=b>=0
        def maskrank(x):
            return rankdata(np.where(valid,x,np.nan),axis=1,nan_policy='omit')
        def centered(x):
            q=maskrank(x)
            return np.nan_to_num(q-np.nanmean(q,axis=1,keepdims=True))
        T=centered(t)
        A=cor(centered(abs(c-np.array(vals)[:,None])),T)
        if label=='two_fields':
            sign=2*((c>np.array(vals)[:,None])&valid).sum(1)/valid.sum(1)-1
        else:sign=B
        out[label]=A+sign*(base-A)
        if label=='all':
            hot=(T/valid.sum(1,keepdims=True)>.2)&valid
            h=(hot*(2*b-1)).sum(1)/hot.sum(1)
            out['high']=A+h*(base-A)
    return pd.DataFrame(out),switch
def run():
    s,l=inputs()
    scores=pd.read_csv(D/'summary.csv',index_col=0)
    rng=np.random.default_rng(183);rows=[];audit=[];samples=[]
    for k in ['Train','Validation']:
        a=pd.read_parquet(k+'.parquet',columns=['date_enc','feature013','feature011','up_lag0','label'])
        for d,g in a.groupby('date_enc'):
            c,t,b=g[['feature013','feature011','up_lag0']].to_numpy(float).T
            est,_=recalc(c[None],t[None],b[None])
            np.testing.assert_allclose(est.iloc[0].values,s.loc[d,est.columns].values,rtol=0,atol=1e-12)
            if d<250:continue
            batches=[]
            for _ in range(4):
                ix=np.argpartition(rng.random((32,len(c))),int(len(c)*.9),axis=1)[:,:int(len(c)*.9)]
                e,h=recalc(c[ix],t[ix],b[ix])
                batches.append(e.assign(switch_neg=h['flat_mode'],switch_global=h['two_fields']))
            z=pd.concat(batches,ignore_index=True)
            samples.append(z[est.columns].to_numpy())
            rows.append(dict(day=d,neg=z.switch_neg.mean(),global_mode=z.switch_global.mean(),**z[est.columns].std().to_dict()))
        for i,j,key in ([(100,150,'f100'),(150,200,'f150'),(200,250,'f200')] if k=='Train' else [(250,275,'val')]):
            g=a[a.date_enc.between(i,j-1)]
            for name in est.columns:
                u=roc_auc_score(g.label,g.date_enc.map(s[name]))
                err=abs(scores.loc[name,key]-u)
                assert err<1e-12
                audit.append(dict(key=name,fold=key,auc=u,error=err))
    f=pd.DataFrame(rows);f.to_csv(D/'perturb.csv',index=False)
    print(f[f.global_mode.gt(0)|f.neg.gt(0)].round(4).to_string(index=False))
    pd.DataFrame(audit).to_csv(D/'audit.csv',index=False)
    q=np.stack(samples)
    p,n=l.iloc[250:].to_numpy(float).T
    den=p[:,None]*(n-p)[None,:]
    auc=.5+.5*(np.sign(q[:,None]-q[None,:])*den[:,:,None,None]).sum((0,1))/den.sum()
    r=pd.DataFrame(auc,columns=est.columns).quantile([.05,.5,.95]);print(r.round(5))
    r.to_csv(D/'perturb_auc.csv')
if __name__=='__main__':
    with threadpool_limits(1):run()
