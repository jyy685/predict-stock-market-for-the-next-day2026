"""Test bounded date shifts on immutable V122 historical scores."""
from imbalance_v165 import D,E,read,np,pd,Path,threadpool_limits
from review_v131 import variants,history,compare_matrix,Table
from verify_v136 import ref,plan,context,SCENES,subset_auc
from sklearn.metrics import roc_auc_score
OUT=Path('Results/V167')
def panel():
    def join(folder):
        return pd.concat([read(folder/(a+'_features.csv')) for a in ('Train','Validation')])
    a,b=join(D),join(E)
    h=history()
    return pd.DataFrame(dict(close=-a['move.z.close'],liquid=-a['prior.z.liq'],amplitude=a['match.z.amp'],
        flow=-b['lag.plain.sum.mean'],effect=-a['move.effect.close'],mechanical=abs(h.b-.5)))
def inputs(tag):
    o={'early':50,'validation':250,'frozen':100}.get(tag)
    if o is None:o=int(tag.split('_')[-1])
    with np.load('outputs/v21/'+tag+'.npz') as a:
        d,y,v=[a[k] for k in ('date','label','V19')]
    h=history()
    t=ref(('long_' if tag in ('early','validation') else '')+tag)
    days,j,cnt=np.unique(d,return_inverse=True,return_counts=True)
    assert np.array_equal(days,t.days) and (np.diff(d)>=0).all()
    base=variants(v,d,h.loc[days],h.loc[:o-2])['V122']
    assert abs(roc_auc_score(y,base)-t.complete()[0])<1.e-11
    return o,t,y,j,base,np.r_[0,cnt.cumsum()]
def pct(tr,x):
    v=np.sort(tr)
    return (np.searchsorted(v,x,'left')+np.searchsorted(v,x,'right')+1)/(len(v)+1)-1
def change(f,o,days):
    assert o<=250 and min(days)>=o
    u=pd.DataFrame({k:pct(f.loc[:o-2,k],f.loc[days,k]) for k in f},index=days)
    u['equal']=u.iloc[:,:4].mean(axis=1)
    a=history().loc[days,'b'].between(.2,.8)
    return .15*pd.concat([u.mul(v,axis=0).add_suffix('.'+tag) for tag,v in [('mixed',a),('tail',~a)]],axis=1)
def scan(f,adjust=change):
    rows={}
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation']:
        o,t,y,j,b,q=inputs(tag)
        use=t.days>=175 if tag=='frozen' else np.ones(len(t.days),bool)
        shifts=adjust(f,o,t.days)
        rows[tag]={k:roc_auc_score(y[use[j]],(b+v.to_numpy()[j])[use[j]])-t.subset(use).complete()[0] for k,v in shifts.items()}
    r=pd.DataFrame(rows)
    a=r[['100','150','200']]
    r['gain']=a.mean(axis=1);r['drop']=(a.sum(axis=1)-a.max(axis=1))/2
    r['offset']=r[['offset_75','offset_125','offset_175']].mean(axis=1)
    r['ok']=(a.gt(0).sum(axis=1)>=2)&(r[['drop','offset','frozen']].min(axis=1)>0)&(r.validation>=0)
    return r
def diagnostics(f,keys,out=OUT,adjust=change):
    o,t,y,j,b,q=inputs('early')
    s=adjust(f,o,t.days)[keys]
    s.to_csv(out/'shifts.csv')
    days=t.days
    far=abs(days[:,None]-days[None,:])>=12
    late=days>=250
    mask=far&(late[:,None]!=late[None,:])
    m=[t.wins[0]]
    rows=[]
    for k,x in s.items():
        pred=b+x.to_numpy()[j]
        w=compare_matrix(y,pred,q)
        assert abs(roc_auc_score(y,pred)-w.sum()/t.den.sum())<1.e-11
        delta=w-t.wins[0]
        def avg(v):return delta[v].sum()/t.den[v].sum()
        drops=[]
        for i in range(9):
            keep=np.arange(len(days))//25!=i
            drops.append(avg(far&keep[:,None]&keep[None,:]))
        rows.append(dict(key=k,gap12=avg(far),cross=avg(mask),train=avg(far&~late[:,None]&~late[None,:]),
                         gap50=avg(abs(days[:,None]-days[None,:])>=50),min_drop=min(drops),positive=sum(np.array(drops)>0)))
        m.append(w)
    h=context();tt=Table(days,np.stack(m),t.den)
    r=pd.DataFrame(rows).set_index('key')
    diffs=[]
    for scene in SCENES:
        a=plan(days,h,scene,18,seed=3217)
        v=subset_auc(tt,a)
        d=v[:,1:]-v[:,0:1]
        r[scene]=d.mean(0);diffs.append(d)
        if scene=='uniform':
            r['p05']=np.quantile(d,.05,axis=0)
            r['p95']=np.quantile(d,.95,axis=0)
            r['high_base']=d[v[:,0]>=.65].mean(0)
    r['d18']=np.vstack(diffs).mean(0);r['win']=(np.vstack(diffs)>0).mean(0)
    return r
def run():
    f=panel()
    a=scan(f)
    a.to_csv(OUT/'folds.csv')
    print(a.sort_values('gain',ascending=False).round(5).to_string(),flush=True)
    keys=list(dict.fromkeys(list(a.index[a.ok])+[a.gain.idxmax(),'equal.tail','equal.mixed','close.tail','effect.tail','mechanical.tail']))
    z=diagnostics(f,keys)
    z.to_csv(OUT/'stress.csv')
    print(z.round(5).to_string(),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()

