"""Evaluate date designs. The event stress never enters the forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from design_v129 import draw
from replay_v126 import table,NAMES,RECENT,REF
from risk_v128 import estimate
OUT=Path('Results/V130')
SCENES=['uniform','today_tail','wide','quiet','network']
R=2048

def context():
    f=[]
    for a,b in [(109,108),(115,115)]:
        v=pd.read_csv(f'Results/V{a}/features.csv',index_col='date_enc')[['span','analyst_change']]
        f.append(v.join(pd.read_csv(f'Results/V{b}/dates.csv',index_col='date_enc',usecols=['date_enc','b','y'])))
    h=pd.concat(f)
    assert h.index.tolist()==list(range(275))
    return h

def weight(x,name):
    if name=='uniform':return np.ones(len(x))
    if name=='tomorrow_tail': z=(x.y<.2)|(x.y>.8)
    elif name=='today_tail': z=(x.b<.2)|(x.b>.8)
    elif name=='wide':z=x.span>=x.span.quantile(.75)
    elif name=='quiet':z=x.span<=x.span.quantile(.25)
    elif name=='network':z=x.analyst_change.abs()>=x.analyst_change.abs().quantile(.75)
    else: raise ValueError(name)
    return np.where(z,4.,1.)

def plan(days,h,scene,k,n=R,seed=130):
    w=weight(h.loc[days],scene)
    return draw(w,k,n,seed+int(days[0])*101+len(days)*11+k)

def value(t,ix,target):
    # Each draw has k diagonal cells and k*(k-1) cross cells.
    # Project their ratio to the requested horizon, keep the empirical class counts.
    k=ix.shape[1]
    assert k>=2 and target>=2
    a=np.arange(len(ix))[:,None]
    m=np.zeros((len(ix),len(t.days)))
    m[a,ix]=1
    assert np.all(m.sum(1)==k)
    def total(mat):
        return ((m@mat)*m).sum(1)+((k-1)/(target-1)-1)*(m@np.diag(mat))
    den=total(t.den)
    assert den.min()>0
    return np.column_stack([total(w)/den for w in t.wins])

def forecast(tabs,h,j,r,target):
    # j and r are candidate and reference arrays, respectively.
    assert 'y' not in h
    delta=lambda v:v[...,j]-v[...,r]
    out={'tie':np.zeros(len(j)),'pooled':np.mean([delta(t.complete()) for t in tabs],0),
         'phase':np.mean([delta(t.phase()) for t in tabs],0)}
    scenes=[]
    for name in SCENES:
        groups=[];ratio=[]
        for t in tabs:
            k=min(4,1+(len(t.days)-1)//12)
            idx=plan(t.days,h,name,k)
            if name=='uniform':
                v=delta(value(t,idx,k))
                if not groups:old=[]
                old.append(v)
            groups.append(delta(value(t,idx,target)))
            ratio.append(k/target)
        x=np.vstack(groups)
        mu=x.mean(0)
        sigma=x.var(0)*np.mean(ratio)
        out[name]=mu
        out[name+'_damped']=mu*mu**2/(mu**2+sigma+1.e-20)
        scenes.append(x)
    out['median']=np.median(np.vstack(old),0)
    out['V128']=np.array([estimate(c)['damped'] for c in np.vstack(old).T])
    out['blend']=np.mean([out[s] for s in SCENES],0)
    out['blend_damped']=np.mean([out[s+'_damped'] for s in SCENES],0)
    return out

def assess(tabs,t,h,k,j,r,name,keys):
    assert all(b.days.max()<=t.days.min()-2 for b in tabs)
    past=h.drop(columns='y').loc[:t.days.min()-2]
    pred=forecast(tabs,past,j,r,k)
    rows=[]
    for scene in SCENES+['tomorrow_tail','grid']:
        if scene=='grid':
            starts=np.arange(len(t.days)-12*(k-1))
            ix=starts[:,None]+np.arange(k)*12
        else:ix=plan(t.days,h,scene,k,seed=9643)
        assert (np.diff(ix,axis=1)>=12).all()
        truth=value(t,ix,k)
        delta=truth[:,j]-truth[:,r]
        for m in ['tie','pooled','phase','median','V128','uniform','uniform_damped','blend','blend_damped','matched','matched_damped']:
            if m.startswith('matched') and scene not in SCENES:continue
            point=pred[m.replace('matched',scene)]
            err=abs(delta-point)
            # Zero predicted delta implies random tie breaking.
            regret=np.where(delta*point<0,abs(delta),np.where(point==0,abs(delta)/2,0))
            for a,key in enumerate(keys):
                rows.append(dict(target=name,scene=scene,k=k,key=key,method=m,forecast=point[a],
                    true_mean=delta[:,a].mean(),mae=err[:,a].mean(),regret=regret[:,a].mean(),
                    correct=(delta[:,a]*point[a]>0).mean() if point[a]!=0 else np.nan))
    return rows

def run():
    h=context()
    panels=[table(s) for s in ('100','150','200','validation')]
    rows=[]
    for a,t in enumerate([*panels[1:],table('frozen')]):
        tabs=[s.subset(s.days<=t.days.min()-2) for s in panels[:min(a+1,3)] if s.days.min()<t.days.min()]
        ix=[NAMES.index(i) for i in RECENT]
        r=[NAMES.index(i) for i in REF]
        rows+=assess(tabs,t,h,[4,4,2,8][a],ix,r,['150','200','validation','frozen'][a],RECENT)
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'walk.csv',index=False)
    s=z[z.scene.isin(SCENES)].groupby('method')[['mae','regret','correct']].mean()
    for v in ('150','200','validation','frozen'):
        s[v]=z[(z.target==v)&z.scene.isin(SCENES)].groupby('method').mae.mean()
    s.to_csv(OUT/'summary.csv')
    print(s.round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

