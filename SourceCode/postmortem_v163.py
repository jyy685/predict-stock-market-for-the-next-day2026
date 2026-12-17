"""Historical risk audit. No change to models and no Test features."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from diagnose_v156 import read,truth,ref
from geometry_v130 import plan,context,SCENES
from design_v129 import draw
from fast_v132 import subset_auc
from pair_scores_v36 import Table
from frozen_v162 import predict
from recenter_v158 import more_features
D=Path('Results/V162')
OUT=Path('Results/V163')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    frozen,manifest=[json.loads((D/f).read_text(encoding='utf-8-sig')) for f in ('freeze.json','manifest.json')]
    for k,v in frozen['hashes'].items():
        assert sha(k)==v,k
    rec=pd.read_csv(D/'reported.csv').iloc[0]
    file=D/manifest['filename']
    assert file.name==frozen['filename']==rec.file and sha(file)==manifest['sha256']==rec.sha256
    frame=pd.read_csv(file)
    ids=pd.read_csv('Submission_sample.csv',usecols=['sample_id']).sample_id
    assert frame.sample_id.equals(ids) and ids.is_unique and frame.label.between(0,1).all() and len(ids)==manifest['rows']
    p,n=truth()
    t=ref('long_early')
    days=t.days
    x=read('Results/V161/early.csv')['one.close']
    assert np.array_equal(days,x.index)
    np.testing.assert_array_equal(t.den,p[days,None]*(n-p)[None,days])
    def factor(z):
        return .5+.5*np.sign(z[:,None]-z[None,:])
    T=Table(days,np.stack([t.wins[0],t.den*factor(x.to_numpy())]),t.den)
    raw=pd.concat([pd.read_parquet(s+'.parquet',columns=['date_enc','label']) for s in ('Train','Validation')])
    checks=[]
    for r in pd.read_csv(D/'replay.csv').itertuples():
        z=read('Results/V161/'+str(r.tag)+'.csv')['one.close']
        sub=raw[raw.date_enc.isin(z.index)]
        a=roc_auc_score(sub.label,sub.date_enc.map(z))
        np.testing.assert_allclose(a,r.auc,rtol=0,atol=1e-12)
        if r.tag=='early':np.testing.assert_allclose(a,T.complete()[1],rtol=0,atol=1e-12)
        checks.append(dict(tag=r.tag,auc=a,rows=len(sub),reversed_auc=1-a,error=abs(a-r.auc)))
    pd.DataFrame(checks).to_csv(OUT/'integrity.csv',index=False)
    stats=[]
    def audit(name,ix):
        assert np.min(np.diff(np.sort(ix,axis=1),axis=1))>=12
        r=np.vstack([subset_auc(T,ix[i:i+2048]) for i in range(0,len(ix),2048)])
        for cond,u in [('all',r),('base_ge_065',r[r[:,0]>=.65])]:
            if not len(u):continue
            b,v=u.T
            d=v-b
            q=np.quantile(d,[.01,.05,.5,.95])
            stats.append(dict(name=name,group=cond,n=len(u),unique_sets=len(np.unique(np.sort(ix,axis=1),axis=0)) if cond=='all' else None,
                base=b.mean(),candidate=v.mean(),delta=d.mean(),win=(d>0).mean(),q01=q[0],q05=q[1],median=q[2],q95=q[3],
                worse_count=int(sum(d<=rec.delta)),worse_rate=(d<=rec.delta).mean(),low_score=(v<=rec.public_score).mean()))
        return r
    ix=draw(np.ones(225),18,32768,163)
    audit('uniform18',ix)
    j=np.random.default_rng(163).permuted(ix,axis=1)
    audit('random5',j[:,:5])
    audit('rest13',j[:,5:])
    h=context()
    scenes=[plan(days,h,s,18,seed=3217) for s in SCENES]
    for s,a in zip(SCENES,scenes):audit(s,a)
    r=audit('five_scenes',np.vstack(scenes))
    np.testing.assert_allclose(np.diff(r,axis=1).mean(),frozen['stress_delta'],atol=1e-12,rtol=0)
    for l in (205,215):
        windows=[]
        for i in range(226-l):
            a=draw(np.ones(l),18,1 if l==205 else 1024,16300+i)+i
            windows.append(a)
            audit(f'pool{l}_{50+i}',a)
        audit(f'pool{l}',np.vstack(windows))
    u=pd.DataFrame(stats)
    u.to_csv(OUT/'risk.csv',index=False)
    print(u[~u.name.str.match('pool.*_')].round(5).to_string(index=False))
    f=more_features()
    f['close']=pd.concat([read('Results/V161/'+s+'_state.csv') for s in ('Train','Validation')]).close
    d=np.arange(200,275)
    rows=[]
    for o in range(50,201,25):
        s=predict(f.loc[:o-2],f.loc[d]).to_numpy()
        if o==50:np.testing.assert_allclose(s,x.loc[d],atol=1e-12,rtol=0)
        m=(d[:,None]>=250)&(d[None,:]<250)&(abs(d[:,None]-d[None,:])>=12)
        den=p[d,None]*(n-p)[None,d]
        def cross(win):return win[m|m.T].sum()/den[m|m.T].sum()
        base=cross(t.wins[0,-75:,-75:])
        rows.append(dict(fit_end=o-2,above=(s[:,None]>s[None,:])[m].mean(),actual=((p/n)[d,None]>(p/n)[None,d])[m].mean(),
             auc=cross(den*factor(s)),fixed_base=base,delta=cross(den*factor(s))-base))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT/'origins.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()

