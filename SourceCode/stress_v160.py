"""Sensitivity to period deletions and the length of score calibration."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from verify_v136 import ref
from diagnose_v156 import read,choice,utility,truth,branches,split,mix,weight,auc,far
from recenter_v158 import more_features,correct
OUT=Path('Results/V160')
def matrix(f,origin,days):
    tr,z=split(f,origin,days)
    m,q,w,d=correct(f,origin,days)
    hot=weight(tr.hot,z.hot)
    g=np.maximum(hot,weight(tr.spectral,z.spectral))
    ac=np.maximum(hot,weight(tr.activity,z.activity))
    amp=d['amplitude_down']
    return pd.DataFrame({'span.raw':mix(m,q,w),'hot.raw':mix(m,q,hot),
       'either.raw':mix(m,q,g),'hot.amp':mix(m,amp,hot),'either.amp':mix(m,amp,g),
       'activity.amp':mix(m,amp,ac),'either.trade':mix(m,d['activity_down'],g)},index=days),g,m,q,q-amp
def stress(scores,t,tag):
    days=t.days
    den=t.den*(abs(days[:,None]-days[None,:])>=12)
    base=t.wins[0]*(den>0)
    assert np.array_equal(days,scores.index)
    def delta(score):return den*(.5+.5*np.sign(score[:,None]-score[None,:]))-base
    B=len(days)//25
    assert B*25==len(days)
    rng=np.random.default_rng(160)
    w=np.repeat(rng.multinomial(B,[1/B]*B,size=4096),25,axis=1).astype(float)
    def totals(m):return ((w@m)*w).sum(1)
    def drop(m):return m.sum()-m.sum(0)-m.sum(1)
    stats=[];blocks=[]
    for k,v in scores.items():
        h=delta(v.to_numpy())
        s=h.sum()/den.sum()
        b=[]
        for i in range(B):
            ok=np.arange(len(days))//25!=i
            ix=np.ix_(ok,ok)
            u=h[ix].sum()/den[ix].sum()
            b.append(u)
            blocks.append(dict(key=k,drop_start=days[i*25],delta=u))
        one=drop(h)/drop(den)
        dist=totals(h)/totals(den)
        stats.append(dict(key=k,delta=s,min_day=one.min(),min_block=min(b),max_block=max(b),
               positive=sum(x>0 for x in b),win=(dist>0).mean(),p05=np.quantile(dist,.05),p95=np.quantile(dist,.95)))
    pd.DataFrame(blocks).to_csv(OUT/(tag+'_blocks.csv'),index=False)
    z=pd.DataFrame(stats).set_index('key')
    z.to_csv(OUT/(tag+'_stress.csv'))
    return z
def run():
    f=more_features()
    t=ref('long_early')
    days=t.days
    s,g,m,q,c=matrix(f,50,days)
    np.testing.assert_allclose(s,read('Results/V159/early.csv')[s.columns],rtol=0,atol=1.e-12)
    z=stress(s,t,'whole')
    print(z.round(5).to_string())
    print(stress(s.loc[:249],t.subset(days<250),'train').round(5).to_string())
    pp,nn=truth()
    p,n=pp[days],nn[days]
    den=t.den*(abs(days[:,None]-days[None,:])>=12)
    base=(t.wins[0]*(den>0)).sum()/den.sum()
    def score(a):return far(a[:,None],p,n)[0]-base
    offsets=[]
    for i in range(len(days)):
        offsets.append(dict(offset=i,gate=score(mix(m,q-c,np.roll(g,i))),
                 correction=score(mix(m,q-np.roll(c,i),g)),both=score(mix(m,q-np.roll(c,i),np.roll(g,i)))))
    tab=pd.DataFrame(offsets).set_index('offset')
    tab.to_csv(OUT/'placebo.csv')
    print((tab.iloc[1:]>=tab.iloc[0]).sum())
    tr=f.iloc[:49]
    h=weight(tr.hot,f.hot.loc[days])
    moments=[]
    for k,u in [('span',weight(tr.span,f.span.loc[days])),('hot',h),('either',g)]:
        for a,b in [(50,149),(150,249),(50,249),(50,274),(250,274)]:
            i=(days>=a)&(days<=b)
            v=utility(days[i],m[i],q[i],p[i],n[i])
            hit,loss=choice(u[i],v)
            moments.append(dict(name=k,start=a,end=b,hit=hit[0],loss=loss[0],weight=u[i].mean(),down=(c[i]>0).sum()))
    pd.DataFrame(moments).to_csv(OUT/'state.csv',index=False)
    rows=[]
    raw=pd.read_parquet('Validation.parquet',columns=['date_enc','label'])
    for origin in range(50,251,25):
        val=np.arange(250,275)
        v,*_=matrix(f,origin,val)
        if origin==250:np.testing.assert_allclose(v,read('Results/V159/validation.csv')[s.columns],rtol=0,atol=1.e-12)
        for k in v:
            u=auc(v[k].to_numpy(),pp[val],nn[val])[0]
            np.testing.assert_allclose(u,roc_auc_score(raw.label,raw.date_enc.map(v[k])),atol=1e-12,rtol=0)
            rows.append(dict(origin=origin,key=k,target='validation',auc=u))
        if origin<=200:
            a=np.arange(200,275)
            h,*_=matrix(f,origin,a)
            w=pp[a,None]*(nn-pp)[None,a]
            mask=(abs(a[:,None]-a[None,:])>=12)&((a[:,None]>=250)!=(a[None,:]>=250))
            for k,r in h.items():
                v=r.to_numpy()
                u=(w*mask*(.5+.5*np.sign(v[:,None]-v[None,:]))).sum()/w[mask].sum()
                rows.append(dict(origin=origin,key=k,target='fixed_cross',auc=u))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'length.csv',index=False)
    print(result.pivot(index=['target','origin'],columns='key',values='auc').round(4).to_string())
    print(pd.DataFrame(moments).round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()

