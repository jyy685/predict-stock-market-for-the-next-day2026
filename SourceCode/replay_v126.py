"""Replicate 14 submitted models on historical folds. Never open Test."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import event_v72 as e
import pair_scores_v36 as old
from pair_market_v24 import aligned
from market_evaluation import compare_matrix
from market_v121 import history,signals,scores
from conditions_v122 import proposals

OUT=Path('Results/V126')
CACHE=Path('outputs/v126')
NAMES=old.NAMES+('V73','V121','V122')
RECENT=NAMES[8:]
REF=('V8-B','V8-B','V12','V21','V73','V73')
def table(tag):
    with np.load(CACHE/(tag+'.npz')) as z:
        assert z['names'].tolist()==list(NAMES)
        return old.Table(z['days'],z['wins'],z['den'])

def build():
    CACHE.mkdir(parents=True,exist_ok=True)
    tr,x=e.panel('Train')
    va,xv=e.panel('Validation')
    keys=pd.concat([tr,va],ignore_index=True)
    flags=e.events(pd.concat([x,xv],ignore_index=True),.1)
    pct=pd.Series(flags.any(1)).groupby(keys.date_enc).mean()
    h=history()
    v73=pd.read_csv('Results/V73/folds.csv').query("name=='adaptive'").set_index('period')
    for tag,(origin,a,b) in old.WINDOWS.items():
        t=old.panel(tag)
        fit=keys.date_enc<origin-1
        beta=e.fit(keys[fit],flags[fit])
        query=flags[keys.date_enc.between(a,b)]
        date,y,base=aligned(tag,origin,a,b,keys)
        w=(np.median(pct.loc[:origin-2])/pct.loc[a:b].clip(lower=1e-9)).clip(upper=1.).loc[date].to_numpy()
        event=query@beta
        v=e.forecast(date,base,event,query,event,query)
        first=w*v['replace']+(1-w)*v['rank']
        np.testing.assert_allclose(roc_auc_score(y,first),v73.loc[tag,'pooled'],atol=1e-11,rtol=0)
        f=h.loc[a:b]
        s=signals(h.loc[:origin-2],f)
        with np.load('outputs/v19/'+tag+'.npz') as z:
            np.testing.assert_array_equal(date,z['dates'])
            np.testing.assert_array_equal(y,z['label'])
            p=z['both']
        out=[first,scores(p,date,s)['joint'],proposals(p,date,s,f)['only_tail']]
        edges=np.r_[0,np.unique(date,return_counts=True)[1].cumsum()]
        add=[]
        for value in out:
            mat=compare_matrix(y,value,edges)
            np.testing.assert_allclose(mat.sum()/t.den.sum(),roc_auc_score(y,value),atol=1e-11,rtol=0)
            add.append(mat)
        np.savez_compressed(CACHE/(tag+'.npz'),names=NAMES,days=t.days,den=t.den,wins=np.concatenate([t.wins,np.stack(add)]))
        print(tag,flush=True)

def public():
    r=pd.read_csv('Results/V36/replication.csv').drop_duplicates('model').set_index('model').public.to_dict()
    for k in RECENT:
        version='V11' if k=='size_safe' else k
        row=pd.read_csv('Results/'+version+'/reported.csv').iloc[0]
        score=row.actual if k=='size_safe' else row.public_score
        if k in r: assert abs(r[k]-score)<1e-10
        r[k]=score
    return pd.Series(r).loc[list(NAMES)]

def run():
    records=[]
    for tag in old.WINDOWS:
        t=table(tag)
        records.append(pd.DataFrame(dict(model=NAMES,window=tag,auc=t.complete(),sparse=t.phase(),
            daily=(np.diagonal(t.wins,axis1=1,axis2=2)/np.diag(t.den)).mean(axis=1))))
    z=pd.concat(records,ignore_index=True)
    z.to_csv(OUT/'replica.csv',index=False)
    c=z.merge(pd.read_csv('Results/V36/replication.csv'),on=['window','model'],validate='1:1')
    assert len(c)==55
    for k in ('auc','sparse','daily'):
        np.testing.assert_allclose(c[k+'_x'],c[k+'_y'],atol=1e-9,rtol=0)
    for version,method in [('V121','joint'),('V122','only_tail')]:
        v=pd.read_csv('Results/'+version+'/compare.csv').rename(columns={'key':'block','name':'method'})
        for item in v[v.method==method].itertuples():
            if item.block in old.WINDOWS:
                row=z[(z.model==version)&(z.window==item.block)].iloc[0]
                np.testing.assert_allclose([row.auc,row["sparse"]],[item.auc,item.sparse],atol=1e-10,rtol=0)
    p=z[z.window.isin(['100','150','200'])].groupby('model')[['auc','sparse','daily']].mean().loc[list(NAMES)]
    for k in ['frozen','validation']:p[k]=z[z.window==k].set_index('model').auc
    p['public']=public()
    p.to_csv(OUT/'scores.csv')
    rows=[]
    for n in [14,11,6,3]:
        r=p.iloc[:11] if n==11 else p.tail(n)
        for key in p.columns[:-1]:
            a=r[key].to_numpy()
            b=r.public.to_numpy()
            wins=np.array([np.sign(a[i]-a[j])*np.sign(b[i]-b[j]) if abs(a[i]-a[j])>1e-10 else 0 for i,j in combinations(range(n),2)])
            rows.append(dict(count=n,metric=key,rho=spearmanr(np.round(a,10),b).statistic,correct=sum(wins>0),
                             ties=sum(wins==0),total=len(wins)))
    q=pd.DataFrame(rows)
    q.to_csv(OUT/'ranking.csv',index=False)
    print(q.round(4).to_string(index=False))
    pred=[]
    for k,ref in zip(RECENT,REF):
        a=p.loc[k]
        b=p.loc[ref]
        pred.append(dict(model=k,ref=ref,actual=a.public,anchor=b.public,delta=a.public-b.public,
                **{j:b.public+a[j]-b[j] for j in p.columns[:-1]}))
    df=pd.DataFrame(pred)
    print(df.round(6).to_string(index=False))
    df.to_csv(OUT/'paired.csv',index=False)
    for v in ['V11','V12','V21']:
        f=next(Path('Results',v).glob('pre_submission*.csv'))
        rec=pd.read_csv(f).iloc[0]
        ans=pd.read_csv(f.parent/'reported.csv').iloc[0]
        assert rec.sha256==ans.sha256
        point=rec.projected if v=='V11' else rec.benchmark_forecast
        actual=ans.actual if v=='V11' else ans.public_score
        print(v,point,actual)
if __name__=='__main__':
    with threadpool_limits(1):
        build()
        run()



