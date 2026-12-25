"""V211. Market increments using the user dictionary, no model fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from extremes_v197 import Study,setup,tags,draw
from credit_v201 import pct

OUT=Path("Results/V211")
LAYERS=['industry','analyst','shareholder']
KEYS=['date_enc','Stk_enc','feature013','feature011']
INPUTS=[f"{name}_{kind}_{var}" for name in LAYERS for kind in ['gap','peer'] for var in ['ret','turn']]

def relative(g):
    assert len(g)>2000 and g.date_enc.nunique()==1
    r,t=g.feature013.to_numpy(),g.feature011.to_numpy()
    n=len(g)
    def X(a,b):
        return -np.corrcoef(a*a,b)[0,1]
    own=X(r,t)
    _,idx,cnt=np.unique(r,return_inverse=True,return_counts=True)
    w=1/cnt[idx]
    bins=(2*rankdata(r)-1).astype(int)*20//(2*n)
    e=w-(np.bincount(bins,weights=w)/np.bincount(bins))[bins]
    def A(b):
        s=np.sign(b)
        return (s-s.mean())@e/n
    own_a=A(t)
    row=dict(day=g.date_enc.iloc[0],x=own,own_A=own_a)
    for kind in ['gap','peer']:
        x=[];a=[]
        for layer in LAYERS:
            prefix=f"{layer}_{kind}_"
            p,q=g[prefix+'ret'].to_numpy(),g[prefix+'turn'].to_numpy()
            x.append(X(p,q));a.append(A(q))
            if kind=='gap':row[layer]=x[-1]-own
        row[kind]=np.mean(x)-own
        row[kind+'_A']=np.mean(a)-own_a
        if kind=='gap':row['gap_only']=np.mean(x)
    return row

def signals():
    g=pd.read_parquet('outputs/v208/features.parquet',columns=KEYS+INPUTS)
    assert g.date_enc.min()==0 and g.date_enc.max()==274 and g.date_enc.nunique()==275
    assert not g.duplicated(['date_enc','Stk_enc']).any() and len(g)==874839
    assert np.isfinite(g.values).all()
    assert g[KEYS[2:]+INPUTS].abs().max().max()<=.5
    a=pd.DataFrame([relative(v) for _,v in g.groupby('date_enc')]).set_index('day')
    assert np.isfinite(a.values).all()
    np.testing.assert_allclose(a.x,pd.read_csv('Results/V191/raw.csv',index_col=0).x,atol=2e-7,rtol=0)
    np.testing.assert_allclose(a.own_A,pd.read_csv('Results/V203/raw.csv',index_col=0).bin20,atol=1e-12,rtol=0)
    a.to_csv(OUT/'signals.csv')
    q=a.apply(pct)
    q['gap_reverse']=-q.gap
    q['x_reverse']=-q.x
    fit=[]
    for name in LAYERS:
        slope,bias=np.polyfit(a.x.iloc[:49],a[name].iloc[:49],1)
        implied=bias+slope*a.x
        assert slope<0 and np.allclose(pct(implied),q.x_reverse)
        q[name+'_resid']=pct(a[name]-implied)
        if name=='shareholder':q['shareholder_net']=q[name]-pct(implied)
        for start,end in [(0,48),(50,249),(250,274)]:
            x=a.loc[start:end]
            fit.append(dict(layer=name,start=start,end=end,slope=slope,bias=bias,
                    corr=x.x.corr(x[name]),rho=x.x.corr(x[name],method='spearman'),
                    saturation=(q[name].loc[start:end].abs()>.979).mean()))
    pd.DataFrame(fit).to_csv(OUT/'dependence.csv',index=False)
    q.to_csv(OUT/'scores.csv')
    return q

def stress(h,mats):
    rows=[];b=[]
    for end in [250,275]:
        mask=h.m['eval' if end==250 else 'far']
        k=(end-50)//25
        w=np.random.default_rng(211).multinomial(k,np.ones(k)/k,4096)
        w=np.vstack([w,1-np.eye(k)]).repeat(25,axis=1)
        w=np.pad(w,((0,0),(0,275-end)))
        def total(a):return ((w@(a*mask))*w).sum(1)
        den=total(h.den)
        for name,m in mats.items():
            g=total(m)/den
            b.append(dict(end=end-1,name=name,omit_min=g[4096:].min(),omit_max=g[4096:].max(),
                p05=np.quantile(g[:4096],.05),p95=np.quantile(g[:4096],.95),win=(g[:4096]>0).mean()))
        for n in [5,13,18]:
            if 1+12*(n-1)>end-50:continue
            ix=draw(np.ones(end-50),n,8192,202*n+end,g=12)
            def tot(a):return a[ix[:,:,None],ix[:,None,:]].sum((1,2))
            den=tot(h.den)
            for name,m in mats.items():
                g=tot(m)/den
                rows.append(dict(end=end-1,name=name,days=n,gain=g.mean(),win=(g>0).mean(),
                    p05=np.quantile(g,.05),p95=np.quantile(g,.95)))
    pd.DataFrame(b).to_csv(OUT/'blocks.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'sparse.csv',index=False)

def run():
    f=signals()
    ref=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag')
    q=pd.read_csv('Results/V203/percentile.csv',index_col=0).blend
    data=setup()
    rows=[];mats={}
    for tag in tags+['offset_225']:
        h=Study(tag,data)
        base=h.M/(1+h.M*h.M)+q.loc[h.d].values/4
        origin=h.compute(base,h.r,True)
        value=h.check_value+origin.sum()/h.den.sum()
        assert abs(value-ref.at[tag,'auc'])<1.e-12
        contrast={}
        for name,v in f.loc[h.d].items():
            delta=h.compute(base+v.values/4,h.r,tag=='validation')-origin
            rec=h.report(delta);rec['baseline']=value
            rows.append(dict(tag=tag,name=name,**rec))
            if tag=='early':mats[name]=delta
            if name in ['shareholder','x_reverse']:contrast[name]=delta
        z=contrast['shareholder']-contrast['x_reverse']
        rec=h.report(z);rec['baseline']=value+contrast['x_reverse'].sum()/h.den.sum()
        rows.append(dict(tag=tag,name='shareholder_vs_x_reverse',**rec))
        if tag=='early':mats['shareholder_vs_x_reverse']=z
        if tag=='early':stress(h,mats)
        print(tag,flush=True)
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'windows.csv',index=False)
    v=s.pivot(index='name',columns='tag',values='gain')
    v['main']=v[['100','150','200']].mean(axis=1)
    v['offset']=v[['offset_75','offset_125','offset_175']].mean(axis=1)
    v['positive9']=(v[tags]>0).sum(axis=1)
    v=v.join(s[s.tag=='early'].set_index('name').drop(columns=['tag','gain','baseline']))
    v['val_opp']=s[s.tag=='validation'].set_index('name').opp
    v.to_csv(OUT/'summary.csv')
    print(v[['main','offset','frozen','validation','positive9','eval','cross','opp','disagree','val_opp']].round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
