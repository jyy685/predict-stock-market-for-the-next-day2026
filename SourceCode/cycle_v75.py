"""Train-only liquidity reset and transaction intensity study."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics

OUT=Path('Results/V75')
SEED=751216
REPS=49

def load():
    keys=['sample_id','date_enc','Stk_enc']
    raw=pd.read_parquet('Train.parquet',columns=keys+['feature012','up_lag0'])
    t=pd.read_parquet('outputs/v19/Train_node.parquet',columns=keys+['turn_grid','liq_grid'])
    v=pd.read_parquet('outputs/v14/Train_features.parquet',columns=keys+['v_ret','v_range','v_missing'])
    x=raw.merge(t,on=keys,validate='1:1').merge(v,on=keys,validate='1:1')
    assert len(x)==len(raw)==len(v)==len(t) and x.date_enc.max()==249
    x=x[(x.v_missing==0)&(x.feature012!=0)].sort_values(['Stk_enc','date_enc']).copy()
    for k in ['turn','liq']:
        x[k]=np.rint(np.expm1(x[k+'_grid'].astype(float)))
    gr=x.groupby('Stk_enc')
    x['prev_l']=gr.liq.shift()
    x['prev_d']=gr.date_enc.shift()
    return x.sort_values(['date_enc','Stk_enc'])

def auxiliary(x):
    hist=[]
    for d,g in x.groupby('date_enc'):
        h=g[(g.prev_d==d-1)&(g.prev_l>60)&(g.v_ret==0)]
        if d:
            assert len(h)>=5
            slope,bias=np.polyfit(h.prev_l,h.liq,1)
            err=np.median(np.abs(h.liq-h.prev_l*slope-bias))
        else:
            slope,bias,err=0.,0.,np.nan
        if slope<.3:
            start=d
        elapsed=d-start+1
        hist.append(dict(date_enc=d,nflat=len(h),slope=slope,bias=bias,mad=err,
                         elapsed=elapsed,expected=1-1/elapsed,error=abs(slope-(1-1/elapsed))))
    return pd.DataFrame(hist).set_index('date_enc')

def intensity(liq,turn,size,ret):
    # Inputs permit one observation day only. Each row is a permutation of the same liquidity field.
    relative=np.log((np.abs(ret)+1e-5)*1e6/(turn+30)/(size-size.min()+.004))
    diff=relative[None,:]-np.log1p(liq)
    moving=ret!=0
    q=np.quantile(diff[:,moving],[.25,.5,.75,.99],axis=1)
    flat_gap=np.median(np.log1p(liq[:,~moving]),axis=1)-np.median(np.log1p(liq[:,moving]),axis=1)
    ratio=np.median(diff[:,ret>0],axis=1)-np.median(diff[:,ret<0],axis=1)
    return np.column_stack([q[1],q[2]-q[0],q[3],flat_gap,ratio])

def build(x):
    base,signals=[],[]
    rng=np.random.default_rng(SEED)
    for d,g in x.groupby('date_enc'):
        l,t,s,r,hl=g[['liq','turn','feature012','v_ret','v_range']].to_numpy(float).T
        order=np.argsort(s)
        l,t,s,r,hl=[z[order] for z in [l,t,s,r,hl]]
        bucket=np.arange(len(l))*10//len(l)
        ix=(rng.random((REPS,len(l)))+bucket).argsort(axis=1)
        assert (bucket[ix]==bucket).all()
        m=intensity(np.vstack([l,l[ix]]),t,s,r)
        signals.append(m)
        breadth=np.mean(g.up_lag0[g.up_lag0>=0])
        base.append([breadth,abs(breadth-.5),np.median(hl),np.log1p(np.median(t)),np.mean(r==0)])
    return np.asarray(base),np.array(signals)

def fit(x,y,k,q):
    p=x[:k]
    z=((x-p.mean(0))/p.std(0).clip(1e-7)).clip(-5,5)
    return Ridge(alpha=k).fit(z[:k],y[:k]).predict(z[q])

def run():
    x=load()
    a=auxiliary(x)
    base,z=build(x)
    a[['breadth','distance','range','turn','flat']]=base
    a[['relative','width','upper','flat_gap','side']]=z[:,0,:]
    a.to_csv(OUT/'inputs.csv')
    assert np.isfinite(z).all() and np.isfinite(base).all()
    print('reset',a.index[a.elapsed==1].tolist(),'error',a.error.describe().to_dict(),flush=True)
    t=pd.read_parquet('Train.parquet',columns=['date_enc','label']).groupby('date_enc').label.agg(['sum','size','mean'])
    np.testing.assert_array_equal(t.index,a.index)
    y=t['mean'].to_numpy()
    aux=np.log(a.elapsed.to_numpy())
    rows,pred,progress=[],[],[]
    for start in [100,150,200,75,125,175,0]:
        k=start-1 if start else 99
        q=np.arange(start,start+50) if start else np.arange(150,250)
        assert k-1<=q.min()-2
        def test(j):
            return fit(np.column_stack([base,z[:,j]]),y,k,q)
        clock=fit(z[:,0],aux,k,q)
        direction=np.sign(np.corrcoef(aux[:k],y[:k])[0,1])
        tests=dict(base=fit(base,y,k,q),add=test(0),alone=fit(z[:,0],y,k,q),
                   early=-clock,learned=clock*direction,low_impact=-z[q,0,0],
                   turnover=base[q,3],reset=(a.flat_gap.to_numpy()[q]<-2).astype(float))
        assert np.isfinite(clock).all()
        for j in range(1,REPS+1):
            tests['fake'+str(j)]=test(j)
        for name,s in tests.items():
            row=metrics(s,t['sum'].to_numpy()[q],t['size'].to_numpy()[q])
            rows.append(dict(start=start,name=name,**row))
            if not name.startswith('fake'):
                pred.extend(dict(start=start,name=name,date_enc=i,score=v) for i,v in zip(q,s))
        progress.append(dict(start=start,rho=spearmanr(clock,aux[q]).statistic,
                             mae=np.mean(abs(np.exp(clock)-a.elapsed.to_numpy()[q])),
                             naive=np.mean(abs(np.median(a.elapsed[:k])-a.elapsed.to_numpy()[q]))))
    pd.DataFrame(pred).to_csv(OUT/'daily.csv',index=False)
    progress=pd.DataFrame(progress)
    progress.to_csv(OUT/'progress.csv',index=False)
    print(progress.round(4))
    rows=pd.DataFrame(rows)
    rows.to_csv(OUT/'folds.csv',index=False)
    r=rows[rows.start.isin([100,150,200])]
    s=r.pivot(index='name',columns='start',values='auc').join(r.groupby('name')[['auc','far','fixed12']].mean())
    s['shift']=rows[rows.start.isin([75,125,175])].groupby('name').auc.mean()
    s['frozen']=rows[rows.start==0].set_index('name').auc
    s['beats']=(s.auc.to_numpy()[:,None]>s.auc[s.index.str.startswith('fake')].to_numpy()).sum(1)
    s.to_csv(OUT/'summary.csv')
    print(s.loc[~s.index.str.startswith('fake')].round(6).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
