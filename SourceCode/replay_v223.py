"""Reconstruct raw predictions from historical snapshots. No Test."""
from score_day_v216 import score_day,market_stats,rank01
from ranks_v209 import inputs,TAGS,pred,Path,pd,np,roc_auc_score,threadpool_limits
from scipy.special import expit
D=Path("Results/V223")
def corr(c,t):return abs(np.corrcoef(rank01(c),rank01(t))[0,1])
def wing(c,t,u,h,rho):
    assert h.shape==(49,4) and rho.shape==(49,)
    anchor=np.median(h[:,0])
    strength=(1+np.sign(corr(c,t)-rho).sum()/50)/2
    X=market_stats(c,t)[0]
    return score_day(c,t,u,h)-anchor-.5*strength*(X-anchor)
def run():
    data=inputs();a=data[0]
    hist=np.array([market_stats(g.feature013,g.feature011) for _,g in a[a.date_enc<49].groupby('date_enc')])
    rho=np.array([corr(g.feature013,g.feature011) for _,g in a[a.date_enc<49].groupby('date_enc')])
    q=pd.read_csv(D/'reference.csv',float_precision='round_trip')
    np.testing.assert_allclose(hist,pd.read_csv('Results/V219/reference.csv',float_precision='round_trip').values,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(rho,q.rho,atol=1e-12,rtol=0)
    np.testing.assert_allclose(hist[:,0],q.X,atol=1e-12,rtol=0)
    expected=pd.read_csv(D/'windows.csv',index_col=0).loc['wing']
    coef=pd.read_csv(D/'mapping.csv',index_col=0,float_precision='round_trip').loc['wing']
    rng=np.random.default_rng(223);rows=[]
    for tag in TAGS:
        d,y,_,_,_,m,_=pred(*data[:4],tag)
        z=a[a.date_enc.isin(d)]
        with np.load('outputs/v21/'+tag+'.npz') as f:v=f['V19'][np.isin(f['date'],d)]
        u=v-pd.Series(v).groupby(d).transform('mean').values+m
        buf=[]
        for day,g in z.groupby('date_enc'):
            c,t=g.feature013.values,g.feature011.values
            s=u[d==day]
            p=wing(c,t,s,hist,rho)
            j=rng.permutation(len(s))
            np.testing.assert_allclose(p[j],wing(c[j],t[j],s[j],hist,rho),rtol=0,atol=1e-12)
            buf.append(p)
        r=np.concatenate(buf)
        prob=expit(coef.intercept+coef.slope*r)
        score=roc_auc_score(y,prob)
        assert abs(score-expected[tag])<1e-11
        if tag=='validation':
            df=pd.read_csv(D/'validation_days.csv')
            np.testing.assert_allclose(pd.Series(prob).groupby(d).mean().values,df.wing,rtol=0,atol=1e-12)
        rows.append(dict(tag=tag,n=len(d),auc=score,error=score-expected[tag]))
    print(rows)
    pd.DataFrame(rows).to_csv(D/'replay.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()
