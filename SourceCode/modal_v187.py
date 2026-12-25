"""Within-day modal prices, integrating independent Bernoulli thinning."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import bdtr,gammaln
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
D=Path('Results/V187')
KEY=['date_enc','feature013','feature011']
def thinning(c,p):
    # Lower value wins ties. For winning count k, all earlier counts must be < k
    # and later ones <= k. All nonempty winning events are disjoint.
    mx=c.max()
    lo=1
    while lo<mx and bdtr(lo,int(mx),p)<1e-11:lo+=1
    idx=np.flatnonzero(c>=lo)
    m=c[idx][None,:]
    k=np.arange(lo,mx+1)[:,None]
    # unique count values for faster CDF calls
    a,inv=np.unique(m.ravel(),return_inverse=True)
    cap=np.minimum(k,a[None,:])
    L=bdtr(np.minimum(k-1,a[None,:]),a[None,:],p)[:,inv]
    R=bdtr(cap,a[None,:],p)[:,inv]
    left=np.ones_like(L);right=np.ones_like(R)
    left[:,1:]=np.cumprod(L[:,:-1],axis=1)
    right[:,:-1]=np.cumprod(R[:,:0:-1],axis=1)[:,::-1]
    pm=np.exp(gammaln(m+1)-gammaln(k+1)-gammaln(np.maximum(m-k,0)+1)+k*np.log(p)+np.maximum(m-k,0)*np.log1p(-p))*(m>=k)
    w=(left*right*pm).sum(0)
    assert abs(w.sum()-1)<1e-8
    out=np.zeros(len(c));out[idx]=w/w.sum()
    return out
def build(g,methods=('mode','thin90','thin50','neighbour')):
    assert set(g)==set(KEY) and g.date_enc.nunique()==1
    r,t=g[KEY[1:]].to_numpy(float).T
    assert np.isfinite(r+t).all()
    R=(rankdata(r)-.5)/len(r)-.5
    X=-np.corrcoef(R*R,rankdata(t))[0,1]
    good=(r!=0)&(t!=0);r,t=r[good],t[good]
    v,c=np.unique(r,return_counts=True)
    modal=c.argmax()
    T=rankdata(t);T-=T.mean();T/=np.linalg.norm(T)
    cache={}
    def score(i):
        if i not in cache:
            d=rankdata(abs(r-v[i]));d-=d.mean()
            A=-np.dot(d,T)/np.linalg.norm(d)
            cache[i]=A+(2*(r>v[i]).mean()-1)*(X-A)
        return cache[i]
    z={'V174':X};audit={'gap':c.max()-np.partition(c,-2)[-2]}
    if 'mode' in methods:z['mode']=score(modal)
    if 'neighbour' in methods:
        from price_v14 import spacing
        gap,_=spacing(v-v[np.argmin(abs(v))])
        j=np.rint((v-v[0])/gap).astype(int)
        assert (np.diff(j)>0).all()
        adjacent=(np.diff(j)==1)
        local=2*c+np.r_[0,c[:-1]*adjacent]+np.r_[c[1:]*adjacent,0]
        peak=np.lexsort((v,-c,-local))[0]
        z['neighbour']=score(peak)
    for name,p in [('thin90',.9),('thin50',.5)]:
        if name not in methods:continue
        w=thinning(c,p)
        audit[name]=w[modal]
        idx=np.flatnonzero(w>1e-8)
        z[name]=np.average([score(i) for i in idx],weights=w[idx])
    return z,audit
def run():
    from stress_v183 import inputs,metrics
    from verify_v136 import daily_draw
    from design_v129 import draw
    ref,l=inputs()
    rows=[];audit=[];pert=[];rng=np.random.default_rng(187)
    for split in ['Train','Validation']:
        g=pd.read_parquet(split+'.parquet',columns=KEY)
        for day,f in g.groupby('date_enc'):
            z,u=build(f)
            rows.append(dict(day=day,**z));audit.append(dict(day=day,**u))
            if day>=250 and (u['thin50']<.995 or day in [255,265,267,268]):
                for rep in range(64):
                    q=f.iloc[rng.choice(len(f),size=round(.9*len(f)),replace=False)]
                    pred,_=build(q)
                    pert.append(dict(day=day,rep=rep,**pred))
    s=pd.DataFrame(rows).set_index('day')
    np.testing.assert_allclose(s['mode'],ref.two_fields,atol=1e-12,rtol=0)
    np.testing.assert_allclose(s.V174,ref.V174,atol=1e-12,rtol=0)
    s.to_csv(D/'daily.csv')
    audit=pd.DataFrame(audit).set_index('day');audit.to_csv(D/'mode_weights.csv')
    noise=pd.DataFrame(pert).groupby('day').std().drop(columns='rep')
    noise.to_csv(D/'perturb.csv')
    a=metrics(s,l)
    p,n=l.to_numpy(float).T
    for tag,rm in [('all',[]),('ordinary',[255,265,267,268])]:
        d=np.setdiff1d(np.arange(250,275),rm)
        a[tag+'_val']=daily_draw(s.to_numpy(),p,n,d[None])[0]
        for idx in [np.arange(50,250),d]:
            pre='tr' if idx[0]==50 else tag
            vals=s.to_numpy()[idx]
            i,j=np.triu_indices(len(idx),1)
            orders=np.sign(vals[i]-vals[j])
            for k,key in enumerate(['V174','mode']):
                a[pre+'_discord_'+key]=(orders!=orders[:,[k]]).mean(0)
    rows=[]
    for end in (250,275):
        for days in (5,13,18):
            for gap in [1,12]:
                if (days-1)*gap>=end-50:continue
                ix=draw(np.ones(end-50),days,4096,187+days+end+gap,g=gap)+50
                vals=daily_draw(s.to_numpy(),p,n,ix)
                for k,v in zip(s,vals.T):
                    delta=v-vals[:,0]
                    strong=vals[:,0]>=.65
                    rows.append(dict(end=end-1,days=days,gap=gap,model=k,gain=delta.mean(),sd=delta.std(),win=(delta>0).mean(),
                         match=(delta==0).mean(),q05=np.quantile(delta,.05),q95=np.quantile(delta,.95),strong_n=strong.sum(),cond=delta[strong].mean() if strong.sum() else np.nan))
    pd.DataFrame(rows).to_csv(D/'draws.csv',index=False)
    a.to_csv(D/'scores.csv')
    print(a[['main','farTr','cross','val','ordinary_val','extTr','extVa','valHigher','tr_discord_mode','all_discord_mode']].round(6).to_string())
    print(noise.round(5).to_string());print(audit.loc[noise.index].round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
