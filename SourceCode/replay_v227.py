"""Single-snapshot scores and independent Train/Validation replay. No publication."""
from score_day_v216 import score_day,rank01,market_stats
from price_v14 import spacing
from ranks_v209 import inputs,TAGS,pred,Path,pd,np,roc_auc_score,threadpool_limits
from scipy.special import expit
D=Path('Results/V227')
def dispersion(c,t,up):
    keep=(c!=0)&(t!=0);zero=c[keep&(up==0)].max()
    dx,align=spacing(c[keep]-zero)
    assert align>.95
    z=np.rint((c[keep]-zero)/dx)
    return np.log(np.ptp(np.quantile(z,[.25,.75])))
def score(c,t,up,u,sync_diff,loc_diff,hist,method='V224_net'):
    """hist contains earlier rows of X,H,A,C,rho,log IQR,signed sync. u is the raw V122 vector."""
    assert 49<=len(hist)<=249 and hist.shape[1]==7
    h=hist[:49]
    x=market_stats(c,t)[0];x0=np.median(h[:,0])
    s=score_day(c,t,u,h[:,:4])-x0
    rho=abs(np.corrcoef(rank01(c),rank01(t))[0,1])
    g=.5+np.sign(rho-h[:,4]).sum()/100
    v=hist[:,5]
    scale=v.std()
    z=(v-v.mean())/scale
    coef=(z@(hist[:,0]-hist[:,0].mean()))/(z@z+len(z)/10)
    point=(dispersion(c,t,up)-v.mean())/scale
    bounded=point.clip(z.min(),z.max())
    weights={'V224_net':1.,'V216_net':0.,'net_no_spread':0.,'net_half':.5,'net_high':float(point>0),
             'net_low':float(point<0),'net_outer':1-1/max(1,abs(bounded))}
    if method!='V216_net':s=s-.5*g*(x-x0)-(1-.5*g)*coef*bounded*weights[method]
    return s+np.sign(sync_diff*np.sign(loc_diff)-h[:,6]).sum()/(100*np.sqrt(len(c)-1))
def run():
    data=inputs();a=data[0]
    e=pd.read_csv("Results/V228/analyst.csv",index_col=0,float_precision='round_trip')
    refs=pd.read_csv(D/'windows.csv',index_col=0)
    cal=pd.read_csv(D/'direction.csv',float_precision='round_trip').query("how=='stock'").set_index('name')
    per=pd.read_csv(D/'perday.csv').query("how=='stock' and name=='V224_net'").set_index('day')
    rows=[];history=[];rng=np.random.default_rng(227)
    for day,g in a[a.date_enc<249].groupby('date_enc'):
        c,t,up=g.feature013.values,g.feature011.values,g.up_lag0.values
        history.append([*market_stats(c,t),abs(np.corrcoef(rank01(c),rank01(t))[0,1]),dispersion(c,t,up),e.change[day]*np.sign(e.late[day])])
    history=np.array(history)
    assert history.shape==(249,7)
    for tag in TAGS:
        d,y,_,_,_,m,_=pred(*data[:4],tag)
        with np.load('outputs/v21/'+tag+'.npz') as f:v=f['V19'][np.isin(f['date'],d)]
        u=v-pd.Series(v).groupby(d).transform('mean').values+m
        prefix=99 if tag=='frozen' else d.min()-1
        buf=[]
        for day,g in a[a.date_enc.isin(d)].groupby('date_enc'):
            args=[g.feature013.values,g.feature011.values,g.up_lag0.values,u[d==day]]
            ref=[e.change[day],e.late[day],history[:prefix]]
            p=score(*args,*ref)
            if tag=='validation':
                j=rng.permutation(len(g))
                np.testing.assert_allclose(p[j],score(*[x[j] for x in args],*ref),rtol=0,atol=1e-12)
                np.testing.assert_allclose(p.mean(),per.score[day],rtol=0,atol=1e-11)
            buf.append(p)
        q=expit(cal.at['V224_net','intercept']+cal.at['V224_net','slope']*np.concatenate(buf))
        val=roc_auc_score(y,q)
        err=val-refs.at['V224_net',tag]
        assert abs(err)<1.e-11,(tag,err)
        rows.append(dict(tag=tag,n=len(y),prefix=prefix,auc=val,error=err))
    out=pd.DataFrame(rows)
    out.to_csv(D/'replay.csv',index=False)
    print(out.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
