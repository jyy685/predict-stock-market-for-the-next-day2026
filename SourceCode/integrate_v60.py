"""V60. Integrate one equity response model over possible next-day breadth."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import roots_jacobi, expit, logit, betaln
from scipy.optimize import minimize
from scipy.stats import beta
from threadpoolctl import threadpool_limits
from functools import lru_cache
import shared_v47 as data
from evaluate_v30 import Block, aligned, TRAIN, PRIMARY, SHIFTS, ev
from explore_v54 import transfer
from audit_v56 import coloring,score_groups

OUT=Path("Results/V60")
CACHE=Path("outputs/v60")
NAMES=['point','two','fixed','integral','integral19']
def write(table,stem):
    pd.DataFrame(table).to_csv(OUT/(stem+'.csv'),index=False,float_format="%.12g")

def basis(m):
    t=2*np.asarray(m)-1
    return np.stack([np.ones_like(t),t,(3*t*t-1)/2,(5*t**3-3*t)/2],axis=-1)

def moments(keys,x):
    y=keys.label.to_numpy(float)
    rows=[]
    for sl in data.blocks(keys):
        a=x[sl].astype(float)
        assert np.max(np.abs(a.mean(0)))<1e-5
        t=y[sl]
        rows.append((t.mean(),a.T@(t-t.mean())/len(a),a.T@a/len(a)))
    return tuple(np.stack(a) for a in zip(*rows))

def response(stats,n):
    # One regularized Newton step from a separate date-specific intercept.
    m,g,h=[a[:n] for a in stats]
    u=basis(m)
    rhs=u.T@g
    weight=m*(1-m)
    gram=np.einsum("ti,tj,t,tab->iajb",u,u,weight,h,optimize=True)
    lhs=gram.reshape(rhs.size,rhs.size)/n+.025*np.eye(rhs.size)
    return np.linalg.solve(lhs,rhs.ravel()/n).reshape(rhs.shape)

def density(y,m,k):
    return betaln(m*k,(1-m)*k)-(m*k-1)*np.log(y)-((1-m)*k-1)*np.log1p(-y)

def precision(daily,fit,rate,intercept):
    u=np.column_stack([daily.dispersion5,daily.persistence.abs()])
    n=len(fit)
    z=((u-u[:n].mean(0))/u[:n].std(0)).clip(-3,3)
    x=np.column_stack([np.ones(len(z)),z])
    def zscore(key):
        return data.v.ndtri(data.v.ecdf(fit[key],fit[key]).clip(.001349898,.998650102)).clip(-3,3)
    D=np.mean([zscore(c) for c in data.v.CONTEXT[:3]],axis=0)
    P=np.tanh(fit.persistence.to_numpy().clip(0)/.05)*zscore('breadth_decay')
    mu=expit(intercept+.4*(D+.25*P))
    results=[]
    for size in [1,3]:
        def precision_at(a):
            return np.exp((x[:,:size]@a).clip(-.7,4.))
        def loss(a):
            return density(rate[:n],mu,precision_at(a)[:n]).mean()+.5*(a[1:]@a[1:])
        opt=minimize(loss,[1.5]+[0.]*(size-1),method="L-BFGS-B")
        if not opt.success:
            raise ValueError(opt.message)
        results.append((precision_at(opt.x),opt.x))
    return results

def nodes(m,k,count):
    a,b=m*k,(1-m)*k
    u,w=roots_jacobi(count,b-1,a-1)
    t=(u+1)/2
    w=w/w.sum()
    np.testing.assert_allclose([w@t,w@((t-m)**2)],[m,m*(1-m)/(1+k)],atol=1e-10)
    return t,w

def scenario(a,coef,m,k0,k):
    r=min(np.sqrt(m*(1-m)/(1+k)),m-1e-6,1-m-1e-6)
    quadrature=[(np.array([m]),np.ones(1)),(np.array([m-r,m+r]),np.ones(2)/2),
                nodes(m,k0,9),nodes(m,k,9),nodes(m,k,19)]
    t=np.concatenate([pair[0] for pair in quadrature])
    logits=(a.astype(float)@coef.T)@basis(t).T
    shift=logit(t)
    for _ in range(10):
        p=expit(logits+shift)
        err=p.mean(0)-t
        if max(abs(err))<1e-11:
            break
        shift-=np.clip(err/(p*(1-p)).mean(0),-1,1)
    assert max(abs(err))<1e-9
    out=[]
    j=0
    for _,w in quadrature:
        out.append(p[:,j:j+len(w)]@w)
        j+=len(w)
    out=np.column_stack(out)
    np.testing.assert_allclose(out.mean(0),m,atol=1e-9,rtol=0)
    return out

def stock_loss(y,p):
    assert np.all((p>0)&(p<1))
    return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))

def run(validation=False):
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    keys,day,x,_=data.inputs()
    stats=moments(keys,x)
    if validation:
        import pair_market_v24 as pm
        chosen=pd.read_csv(OUT/'summary.csv')
        assert set(chosen.loc[chosen.screen,'model'])=={'integral','rank_integral'}
        val,vd,vx,_=data.inputs("Validation")
        day=pd.concat([day,vd])
    day=day.join(pd.read_parquet('outputs/market_v5/daily.parquet',columns=['dispersion5','date_enc'],
                                 filters=[('date_enc','<',275 if validation else 250)]))
    assert day.notna().all().all()
    fits=[]
    @lru_cache(None)
    def build(origin):
        n=origin-1
        intercept=logit(stats[0][:n].mean())
        coef=response(stats,n)
        (k0,_),(k,b)=precision(day,day.iloc[:n][data.v.CONTEXT],stats[0],intercept)
        fits.append(dict(origin=origin,fit_end=n-1,intercept=intercept,fixed=k0[0],
                         logk=b[0],dispersion=b[1],abs_persistence=b[2]))
        return intercept,coef,k0[0],k
    rows,daily,draws,panels=[],[],[],[]
    for tag in (['validation'] if validation else PRIMARY+SHIFTS+['frozen']):
        if validation:
            origin,start,end=250,250,274
            b=Block(*pm.aligned(tag,origin,start,end,val))
        else:
            origin,start,end=TRAIN[tag]
            b=Block(*aligned(tag,origin,start,end,keys))
        intercept,coef,k0,k=build(origin)
        mu=expit(intercept+.4*b.level)
        pred=[]
        prob0=expit(intercept+.4*b.base)
        sl=data.blocks(val if validation else keys)
        for i,d in enumerate(b.days):
            obs=vx[sl[i]] if validation else x[sl[d]]
            pred.append(scenario(obs,coef,mu[i],k0,k[d]))
            y=b.y[b.bounds[i]:b.bounds[i+1]]
            a=dict(period=tag,date_enc=d,actual=b.rate[i],mu=mu[i],k=k[d],k0=k0,
                   v21_loss=stock_loss(y,prob0[b.bounds[i]:b.bounds[i+1]]))
            for label,prec in [('fixed',k0),('variable',k[d])]:
                lo,hi=beta.ppf([.1,.9],mu[i]*prec,(1-mu[i])*prec)
                a[label+'_nll']=density(b.rate[i],mu[i],prec)
                a[label+'_coverage']=float(lo<=b.rate[i]<=hi)
                a[label+'_width']=hi-lo
            for name,col in zip(NAMES,pred[-1].T):
                a[name+'_loss']=stock_loss(y,col)
            daily.append(a)
        raw=dict(zip(NAMES,np.concatenate(pred).T))
        scale_error=max(abs(raw['integral']-raw['integral19']))
        for name in ['point','fixed','integral']:
            raw['rank_'+name]=np.concatenate([transfer(raw[name][l:r],b.base[l:r]) for l,r in zip(b.bounds,b.bounds[1:])])
        np.savez_compressed(CACHE/(tag+'.npz'),**raw)
        mats={'base':b.wins['V21']}
        for name,s in dict(V21=b.base,**raw).items():
            _,w,pairs,level,dayauc=ev.block_metrics(b.y,b.date,s)
            np.testing.assert_array_equal(pairs,b.pairs)
            if not name.startswith('rank_') and name!='V21':
                np.testing.assert_allclose(level,mu,atol=1e-8)
            rows.append(dict(period=tag,**b.compare(name,'V21',w),max_quad_error=scale_error))
            mats[name]=w
        if tag in PRIMARY:
            draws.append(ev.paired_tests(mats,b.pairs,origin)[1])
            panels.append([b.pairs,b.wins['V21'],mats['point'],mats['integral'],mats['rank_integral']])
        print(tag,scale_error,flush=True)
    if validation:
        write(fits,'validation_fit')
        write(daily,'validation_days')
        write(rows,'validation')
        print(pd.DataFrame(rows)[['model','pooled','daily','far','sparse12','gain_pooled','gain_daily','min_loo','max_loo']].round(7).to_string(index=False))
        print(pd.DataFrame(daily).mean(numeric_only=True))
        return
    write(fits,"fits")
    write(daily,"daily")
    write(rows,"folds")
    t=pd.DataFrame(rows)
    m=t[t.period.isin(PRIMARY)]
    base=pd.DataFrame(daily)
    scores=base[base.period.isin(PRIMARY)].mean(numeric_only=True)
    write([scores],"diagnostics")
    summary=[]
    for name,g in m.groupby("model",sort=False):
        r=g[['pooled','daily','far','sparse12','gain_pooled','gain_daily','gain_far','gain_four']].mean().to_dict()
        r["wins"]=int((g.gain_pooled>0).sum())
        r["shift"]=t[(t.model==name)&t.period.isin(SHIFTS)].gain_pooled.mean()
        r["frozen"]=t[(t.model==name)&(t.period=='frozen')].gain_pooled.item()
        r['low'],r['high']=np.quantile(np.mean([d[name] for d in draws],axis=0),[.025,.975])
        r['screen']=(name in ['integral','rank_integral'] and scores.integral_loss<scores.point_loss
            and m[m.model=='integral'].daily.mean()>m[m.model=='point'].daily.mean()
            and r['wins']>=2 and min(r['gain_pooled'],r['gain_daily'],r['gain_far'])>0
            and min(r['shift'],r['frozen'])>=0)
        summary.append(dict(model=name,**r))
    write(summary,'summary')
    print(pd.DataFrame(summary).round(7).to_string(index=False))
    print(scores)
    rng=np.random.default_rng(601216)
    stress=[]
    for k in range(13,17):
        scores=np.mean([score_groups(coloring(k,rng),k,mat) for mat in panels],axis=0)
        for j,name in enumerate(['point','integral','rank_integral'],1):
            delta=scores[:,j]-scores[:,0]
            lo,hi=np.quantile(delta,[.05,.95])
            stress.append(dict(k=k,model=name,delta=delta.mean(),positive=(delta>0).mean(),p05=lo,p95=hi))
    write(stress,'stress')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument('--validation',action='store_true')
        run(parser.parse_args().validation)

