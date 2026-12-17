"""Single daily score evaluation, including direct gap restrictions and varying pools."""
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import lattice_v143 as grid
import units_v144 as units
import ratio_v145 as ratio
import mirror_v146 as mirror
from lattice_v143 import read,labels,far
from market_only_v138 import evaluate
from verify_v136 import ref,subset_auc,daily_draw
from design_v129 import draw
OUT=Path('Results/V147')
MODULES=[grid,units,ratio,mirror]
def freeze():
    rows=[]
    for mod in (grid,units,mirror):
        z=pd.read_csv(mod.OUT/'lock.csv')
        for c in z.itertuples():
            rows.append(dict(origin=mod.OUT.name,field=c.field,sign=c.direction,source=c.source))
    rows.append(dict(origin='V143',field='low.raw',sign=1,source='V139'))
    for name in pd.read_csv(ratio.OUT/'calibration.csv').name.unique():
        rows.append(dict(origin='V145',field=name,sign=1,source='ratio'))
    s=pd.DataFrame(rows)
    s['key']=np.where(s.sign==1,'','-')+s.field
    assert s.key.is_unique
    s.to_csv(OUT/'list.csv',index=False)
    return s
def collect(s):
    fixed=[]
    for mod in MODULES:
        path=mod.OUT/'Validation.csv'
        if not path.exists():mod.make('Validation')
        z=pd.concat([read(mod.OUT/(split+'.csv')) for split in ['Train','Validation']])
        assert z.index.tolist()==list(range(275))
        if mod==ratio:base=z
        else:fixed.append(z)
    f=pd.concat(fixed,axis=1)
    assert f.columns.is_unique and np.isfinite(f.to_numpy()).all()
    np.testing.assert_allclose(f['w1.cos'],-f['mirror.cos'],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(f['low.raw'],read('Results/V139/diversity.csv').quiet,atol=1.e-12,rtol=0)
    def forecast(tag,days,origin,p,n):
        u,coeff=ratio.forecast(base,origin,days)
        v=pd.concat([f.loc[days],u],axis=1)[s.field]
        v.columns=s.key
        return v*s.sign.to_numpy()
    return forecast
def distance(OUT=OUT):
    p,n=pd.concat([labels(a) for a in ['Train','Validation']]).to_numpy(float).T
    z=read(OUT/'scores.csv')
    rows=[]
    for name,tag,source,end,gap in [('late','frozen','frozen',250,12),('train','long_early','early',250,12),
                  ('whole','long_early','early',275,12),('long','long_early','early',275,50),
                  ('extreme_gap','long_early','early',275,100),('val','long_validation','validation',275,12)]:
        t=ref(tag)
        t=t.subset(t.days<end)
        ds=t.days
        v=read(OUT/(source+'.csv')).loc[ds,z.index]
        mask=abs(ds[:,None]-ds[None,:])>=gap
        base=t.wins[0][mask].sum()/t.den[mask].sum()
        a=far(v.to_numpy(),p[ds],n[ds],gap)
        z['far_'+name]=a
        z['delta_'+name]=a-base
        rows.append(dict(panel=name,first=ds.min(),last=ds.max(),min_gap=gap,base=base))
    pd.DataFrame(rows).to_csv(OUT/'references.csv',index=False)
    t=ref('long_early')
    f=read(OUT/'early.csv')
    assert np.array_equal(f.index,t.days)
    for size in [205,215,225]:
        sims=[]
        for i in range(226-size):
            ix=draw(np.ones(size),18,1 if size==205 else 1024,147+i+size)+i
            a=daily_draw(f.to_numpy(),p[t.days],n[t.days],ix)
            b=subset_auc(t,ix)
            sims.append((a-b).mean(0))
        z['pool'+str(size)]=np.mean(sims,0)
        z['min'+str(size)]=np.min(sims,0)
    z['pass_all']=z.gate&z[['delta_late','delta_whole','delta_long','pool215','pool225']].gt(0).all(axis=1)
    z.to_csv(OUT/'comparison.csv')
    cols=['mean3','frozen','validation','d18','win18','far_late','delta_whole','delta_long','pool215','pool225']
    print(z.nlargest(9,'delta_whole')[cols].round(5).to_string())
    print(z.nlargest(6,'validation')[cols].round(5).to_string())
    print('passing',z.gate.sum(),z.pass_all.sum(),len(z))
    print(pd.DataFrame(rows))
if __name__=='__main__':
    with threadpool_limits(1):
        s=freeze()
        evaluate(collect(s),OUT)
        distance()


