"""Incremental historical test relative to V172, not a new leaderboard fit."""
from conditional_v171 import factors,conditional
from adjust_v167 import *
ROOT=Path('Results/V173')
def extra(f,o,d):
    u=conditional(f,o,d).filter(regex='mixed$')
    m=u.pop('mirror.mixed')
    return m,pd.concat([u.add_prefix('add.'),((u.sub(m,axis=0))/2).add_prefix('blend.')],axis=1)
def run():
    f=factors()
    rows={}
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']:
        o,t,y,j,b,q=inputs(tag)
        m,a=extra(f,o,t.days)
        pred=b+m.to_numpy()[j]
        use=t.days[j]>=175 if tag=='frozen' else np.ones(len(y),bool)
        s=roc_auc_score(y[use],pred[use])
        assert abs(s-read('Results/V172/replay.csv').loc[tag,'adjusted'])<1.e-11
        rows[tag]={k:roc_auc_score(y[use],(pred+v.to_numpy()[j])[use])-s for k,v in a.items()}
    z=pd.DataFrame(rows)
    x=z[['100','150','200']]
    z['gain']=x.mean(axis=1);z['drop']=(x.sum(axis=1)-x.max(axis=1))/2
    z['offset']=z[['offset_75','offset_125','offset_175']].mean(axis=1)
    z['ok']=(x.gt(0).sum(axis=1)>=2)&(z[['drop','offset','frozen']].min(axis=1)>0)&(z.validation>=0)
    z.to_csv(ROOT/'folds.csv')
    print(z.round(6).to_string(),flush=True)
    d=t.days
    far=abs(d[:,None]-d[None,:])>=12
    h=history().b.loc[d].to_numpy()
    matched=far&(abs(h[:,None]-h[None,:])<=.05)
    cross=far&((d[:,None]>=250)!=(d[None,:]>=250))
    base=compare_matrix(y,pred,q)
    mats=[base]
    stats=[]
    for k,v in a.items():
        w=compare_matrix(y,pred+v.to_numpy()[j],q)
        mats.append(w)
        def effect(mask):return (w-base)[mask].sum()/t.den[mask].sum()
        drops=[]
        for i in range(9):
            keep=np.arange(len(d))//25!=i
            drops.append(effect(far&keep[:,None]&keep[None,:]))
        stats.append(dict(key=k,delta=effect(far),cross=effect(cross),matched=effect(matched),min_drop=min(drops)))
    r=pd.DataFrame(stats).set_index('key')
    diffs=[];t2=Table(d,np.stack(mats),t.den)
    for scene in SCENES:
        vals=subset_auc(t2,plan(d,context(),scene,18,seed=3217))
        diff=vals[:,1:]-vals[:,0:1]
        r[scene]=diff.mean(0)
        diffs.append(diff)
    r['d18']=np.vstack(diffs).mean(0);r['win']=np.mean(np.vstack(diffs)>0,axis=0)
    r['eligible']=z.ok&(r[['cross','delta','min_drop','d18']].min(axis=1)>0)
    r.to_csv(ROOT/'stress.csv')
    print(r.round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

