"""No inference and no new tuning. Decomposition and matched-date controls."""
from adjust_v167 import *
from imbalance_v165 import auc,labels,far
ROOT=Path('Results/V168')
def mechanism():
    f=panel()
    m=-f.close
    e=-f.effect
    assert e.min()>0
    a=pd.DataFrame(dict(z=-m,effect=-e,scale=-m/e,breadth=f.mechanical))
    np.testing.assert_allclose(-a.effect*a.scale,a.z)
    lab=pd.concat([labels(k) for k in ['Train','Validation']])
    p,n=lab.to_numpy(float).T
    periods=[]
    for i,j in [(0,49),(50,100),(100,150),(150,200),(200,250),(50,250),(250,275)]:
        d=np.arange(i,j)
        t=(p/n)[d];ext=(t<=.2)|(t>=.8)
        for k,s in a.items():
            x=s.loc[d].to_numpy()
            periods.append(dict(start=i,end=j-1,key=k,average=x.mean(),sd=x.std(),count=len(x),
              corr_breadth=np.corrcoef(x,a.breadth.loc[d])[0,1],corr_next=np.corrcoef(x,t)[0,1],extreme_n=sum(ext),
              dir_auc=roc_auc_score(t[ext]>.5,x[ext]) if len(np.unique(t[ext]>.5))==2 else np.nan,
              pooled=auc(x,p[d],n[d])[0]))
    z=pd.DataFrame(periods)
    z.to_csv(ROOT/'scale.csv',index=False)
    print(z[(z.start>=250)|((z.start==50)&(z.end==249))].round(4).to_string(index=False))
def ablate(f,o,days):
    x=change(f,o,days).filter(regex='mixed$')
    a=x['equal.mixed']
    z=pd.DataFrame({'full':a,'reverse':-a})
    for k in ['close','liquid','amplitude','flow']:
        z['without_'+k]=(4*a-x[k+'.mixed'])/3
    return z
def permutation():
    f=panel()
    z=scan(f,ablate)
    print(z.round(6).to_string(),flush=True)
    z.to_csv(ROOT/'omission.csv')
    rng=np.random.default_rng(168)
    rows=[];detail=[]
    for tag in ['100','150','200']:
        o,t,y,j,b,q=inputs(tag)
        days=t.days
        x=ablate(f,o,days).full.to_numpy()
        a=history().loc[days,'b'].to_numpy()
        groups=np.where((a<.2)|(a>.8),-1,np.digitize(a,[.35,.5,.65]))
        assert np.all(x[groups<0]==0.)
        # Compute exact Wilcoxon count via ordered scores and midranks.
        npairs=int(y.sum())*int(len(y)-y.sum())
        def score(v):
            p=b+v[j]
            i=np.argsort(p)
            s=y[i].astype(np.int64)
            hits=int(s@np.cumsum(1-s))
            same=p[i[1:]]==p[i[:-1]]
            if same.any():return roc_auc_score(y,p)-t.complete()[0]
            return hits/npairs-t.complete()[0]
        res=[score(x)]
        assert abs(res[0]-z.loc['full',tag])<1e-11
        for r in range(99):
            u=x.copy()
            for k in range(4):
                ix=np.where(groups==k)[0]
                u[ix]=rng.permutation(x[ix])
            res.append(score(u))
        rows.append(res)
        detail.append(dict(tag=tag,real=res[0],placebo=np.mean(res[1:]),at_least=sum(v>=res[0] for v in res[1:])))
    s=pd.DataFrame(np.array(rows).T,columns=['100','150','200'])
    s['avg']=s.mean(axis=1)
    s.to_csv(ROOT/'permutations.csv',index_label='trial')
    print(detail)
    print(s.avg[0],s.avg[1:].mean(),sum(s.avg[1:]>=s.avg[0]))
if __name__=='__main__':
    with threadpool_limits(1):
        mechanism()
        permutation()

