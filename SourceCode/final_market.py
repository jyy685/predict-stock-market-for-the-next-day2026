"""Frozen market scores. One label-free date per call. No external data."""
import numpy as np
import pandas as pd
from score_day_v216 import market_stats,rank01,score_day
from scipy.special import expit,logit
from scipy.stats import rankdata
COLS=['date_enc','Stk_enc','sample_id',*[f'feature{i:03d}' for i in [1,2,3,11,12,13,14]],*[f'up_lag{i}' for i in range(5)]]
KEYS=['X','H','A','C','rho','spread','edge','degree','size']
def describe(g,rel):
    from features_v14 import snapshot
    from price_v14 import spacing
    assert 'label' not in g and g.date_enc.nunique()==1
    day=int(g.date_enc.iloc[0])
    g=g[COLS].sort_values('Stk_enc').reset_index(drop=True)
    c,t,up=g.feature013.values,g.feature011.values,g.up_lag0.values
    good=(c!=0)&(t!=0);v=c[good]-c[good&(up==0)].max()
    dx,ok=spacing(v);assert ok>.95
    spread=np.log(np.ptp(np.quantile(np.rint(v/dx),[.25,.75])))
    rho=abs(np.corrcoef(rank01(c),rank01(t))[0,1])
    h,_=snapshot(g)
    np.testing.assert_array_equal(h.sample_id,g.sample_id)
    keep=(h.v_missing==0)&(g.feature011!=0)&(g.feature012!=0)&(g[COLS[-5:]]>=0).all(axis=1)
    a=g[keep];idx=pd.Index(a.Stk_enc)
    l,r,w=h.loc[keep,['v_bounce','v_pullback','v_range']].to_numpy(float).T
    loc=(l-r)/np.maximum(w,1.5e-5);loc-=loc.mean()
    e=rel.read_row_group(day,columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
    assert (e['date_enc'].to_numpy()==day).all()
    cat=e['relation'].combine_chunks()
    sel=cat.indices.to_numpy()==cat.dictionary.to_pylist().index('analyst')
    i,j=[idx.get_indexer(e[k].to_numpy()[sel]) for k in ['Stk_enc1','Stk_enc2']]
    k=(i>=0)&(j>=0);i=i[k];j=j[k]
    degree=np.bincount(np.r_[i,j],minlength=len(a))
    u=a[COLS[-5:]].to_numpy(float);p=u.mean(0);x=(u-p)/np.sqrt((p*(1-p)).clip(.0001))
    def change(z,q):
        return (z[0]-z[1:].mean())*np.sign(q@loc)
    edge=change((x[i]*x[j]).mean(0),degree)
    def bias(q):return change(((q/q.sum())@x)**2,q)
    return np.array([*market_stats(c,t),rho,spread,edge,bias(degree),bias((rankdata(a.feature012)-.5)/len(a))])
def scores(g,u,z,h):
    s=score_day(g.feature013,g.feature011,u,h[:49,:4])
    center=np.median(h[:49,0]);scale=.5/np.sqrt(len(g)-1)
    rho,edge,degree,size=np.sign(z[[4,6,7,8]]-h[:49,[4,6,7,8]]).sum(0)/50
    alpha=1-(1+rho)/4
    x=h[:,5];v=(x-x.mean())/x.std()
    shift=np.clip((z[5]-x.mean())/x.std(),v.min(),v.max())*(v@(h[:,0]-h[:,0].mean()))/(v@v+len(v)/10)
    return dict(V216=s,net=s-center+scale*edge,degree=s-z[0]+alpha*(z[0]-center)+scale*degree,
                size=s-z[0]+alpha*(z[0]-center-shift)+scale*size)
def infer(root,base,cfg,h,keys,verify=False):
    import pyarrow.parquet as pq
    t=pd.read_csv(root/'Submission_sample.csv')
    a=pd.read_parquet(root/'Test.parquet',columns=COLS).set_index('sample_id',drop=False)
    src=base.set_index('sample_id')
    assert list(t)==['sample_id','label'] and len(t)==len(a)==len(src)==57138
    assert a.index.is_unique and t.sample_id.is_unique and src.index.is_unique and set(t.sample_id)==set(src.index)==set(a.index)
    assert sorted(a.date_enc.unique())==list(range(275,293))
    aux=cfg['aux'];a['aux']=(logit(src.label)-aux['intercept'])/aux['slope']
    assert np.isfinite(a.aux).all()
    rel=pq.ParquetFile(root/'Relation.parquet',read_dictionary=['relation'])
    for _,g in a.groupby('date_enc'):
        u=g.aux.values
        def calc(g,u):
            if list(keys)==['V216']:return dict(V216=score_day(g.feature013,g.feature011,u,h[:49,:4]))
            return scores(g,u,describe(g,rel),h)
        out=calc(g,u)
        if verify:
            j=np.random.default_rng(246).permutation(len(g))
            alt=calc(g.iloc[j],u[j])
        for key in keys:
            if verify:np.testing.assert_allclose(alt[key],out[key][j],rtol=0,atol=1.e-11)
            c=cfg['methods'][key];prob=expit(out[key]*c['slope']+c['intercept'])
            assert np.isfinite(prob).all() and min(prob)>0 and max(prob)<1
            np.testing.assert_array_equal(rankdata(prob),rankdata(u))
            a.loc[g.index,key]=prob
    return {k:t.assign(label=a.loc[t.sample_id,k].values) for k in keys}
