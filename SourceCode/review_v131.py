"""Paired historical re-evaluation. No new fitting in this module."""
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from geometry_v130 import context,forecast,SCENES
from replay_v126 import NAMES,table
from pair_scores_v36 import Table
from market_evaluation import compare_matrix
from market_v121 import signals,history,scores
from conditions_v122 import proposals
from components_v124 import side
from explore_v54 import crossed
OUT=Path('Results/V131')
CACHE=Path('outputs/v130')
MAIN=['100','150','200']
SHIFT=['offset_75','offset_125','offset_175']
def variants(b,d,x,tr):
    s=signals(tr,x)
    alt=proposals(b,d,s,x)
    more=scores(b,d,s)
    z=np.sort(tr.mean4)
    old=.3*((np.searchsorted(z,tr.mean4,'left')+np.searchsorted(z,tr.mean4,'right')+1)/(len(z)+1)-1)
    adj=np.zeros(len(d))
    for i in (-1,1):
        u=old[side(tr.b)==i]
        adj[side(x.loc[d,'b'])==i]=u.mean() if len(u) else 0
    return dict(V19=b,V122=alt['only_tail'],V121=more['joint'],V125=alt['only_tail']-adj,
                sync_all=alt['all_days'],sync_soft=alt['uncertain'],normalized=more['normalized'],
                hybrid=more['hybrid'],agreement=more['consensus'])

def archived(tag):
    origin=100 if tag=='frozen' else int(tag.split('_')[-1])
    with np.load('outputs/v21/'+tag+'.npz') as src:
        d,y,base,b=[src[c] for c in ('date','label','V21','V19')]
    h=history(False)
    days,idx,n=np.unique(d,return_inverse=True,return_counts=True)
    bounds=np.r_[0,n.cumsum()]
    pos=np.add.reduceat(y,bounds[:-1]).astype(float)
    den=np.outer(pos,n-pos)
    v=variants(b,d,h.loc[days],h.loc[:origin-2])
    v['V21']=base
    for module,cols in [('20',['stable']),('27',['ordinal20']),('29',['hurdle']),('35',['limit']),
                        ('38',['full']),('60',['integral','rank_integral'])]+([('62',['pooled','fixed97'])] if tag in MAIN else []):
        with np.load('outputs/v'+module+'/'+tag+'.npz') as f:
            for k,a in [('date',d),('label',y),('V21',base)]:
                if k in f:np.testing.assert_allclose(f[k],a,atol=1e-9,rtol=0)
            for col in cols:v['V'+module+'_'+col]=f[col]
    z=pd.read_csv('Results/V54/daily.csv').query('period==@tag').set_index('date_enc')
    assert z.fit_end.max()==origin-2
    for k in ['anchor','linear','direct']:v['V54_'+k]=base+.1*z.loc[d,k].to_numpy()
    with np.load(f'outputs/v52/cells/pred_{origin}_{days[0]}.npz') as f:
        v['V52']=f['dispersion']
    for k,r in crossed(base,v['V52'],bounds).items():v['V55_'+k]=r
    mats={}
    for key,a in v.items():
        assert a.shape==y.shape and np.isfinite(a).all()
        mats[key]=compare_matrix(y,a,bounds)
    for path,col,key in [('45','local','V45'),('47','within','V47'),('49','set_prior','V49'),('52/cells','dispersion','V52')]:
        with np.load(f'outputs/v{path}/{tag}.npz') as f:
            np.testing.assert_array_equal(d,f['date'])
            np.testing.assert_array_equal(den,f['pairs'])
            if key in mats:np.testing.assert_array_equal(mats[key],f[col])
            mats[key]=f[col]
    if tag not in SHIFT:
        old=table(tag)
        for key in ['V21','V121','V122']:np.testing.assert_array_equal(mats[key],old.wins[NAMES.index(key)])
        mats['V73']=old.wins[NAMES.index('V73')]
    np.savez_compressed(CACHE/(tag+'.npz'),days=days,den=den,wins=np.stack(list(mats.values())),keys=list(mats))
    print(tag,len(mats),flush=True)

def get(tag):
    with np.load(CACHE/(tag+'.npz')) as z:
        return Table(z['days'],z['wins'],z['den']),z['keys'].tolist()

def report():
    h=context().iloc[:250].drop(columns='y')
    rows=[]
    for tag in MAIN+SHIFT+['frozen']:
        t,names=get(tag)
        j=np.arange(len(names))
        r=np.full(len(names),names.index('V122'))
        preds=forecast([t],h,j,r,18)
        for i,name in enumerate(names):
            rows.append(dict(block=tag,name=name,group='main' if tag in MAIN else ('shift' if tag in SHIFT else tag),
                auc=t.complete()[i],**{k:u[i] for k,u in preds.items()}))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'folds.csv',index=False)
    main=f[f.group=='main'].groupby('name').mean(numeric_only=True)
    for k in ['shift','frozen']:
        z=f[f.group==k].groupby('name').mean(numeric_only=True)
        main[k]=z.blend
        main[k+'_damped']=z.blend_damped
    for k,goal in [('V45',.570529026784),('V47',.570890447157),('V49',.567458978804),
                   ('V54_anchor',.565818509295),('V60_integral',.565882283812),('V52',.573551079089)]:
        assert abs(main.loc[k,'auc']-goal)<1e-8,(k,main.loc[k,'auc'],goal)
    main['screen']=(main[['blend','shift','frozen']]>0).all(axis=1)
    main['scenario_min']=main[SCENES].min(axis=1)
    main=main.sort_values('blend',ascending=False)
    main.to_csv(OUT/'summary.csv')
    print(main[['phase','V128','blend','blend_damped','shift','frozen','scenario_min','screen']].round(5).to_string())

if __name__=='__main__':
    with threadpool_limits(1):
        for tag in MAIN+SHIFT+['frozen']:archived(tag)
        report()

