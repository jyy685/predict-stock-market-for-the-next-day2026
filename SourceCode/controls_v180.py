"""Compare same-day anchors with regression on a fixed historical prefix."""
from copula_v175 import load,metrics,pd,np,Path,threadpool_limits
D=Path('Results/V180')
def raw():
    a=pd.read_csv('Results/V179/daily.csv',index_col=0,float_precision='round_trip')
    x,l=load()
    np.testing.assert_allclose(x.S,a.S,atol=1e-13,rtol=0)
    return a,l
def scores(a,n):
    assert n<=250
    s=a.S;c=a.odd;B=2*a.b-1;z=s-s.iloc[:n].mean()
    q=dict(V174=s,V177=z*(1+B),breadth=B,zero=a.zero,depend=-a.dependence,angle=np.arctan2(c,-s))
    for name,h in dict(linear=np.hypot(c,s)+s,group=np.sqrt(a.odd_power+s*s)+s,zero=s-a.zero,intra=a.intra-a.zero,dep=a.dependence+s,cp=c*c).items():
        for p,k in dict(res=0,direct=B,odd=c,double=2*B).items():
            q[name+p]=s-h+k*h
    for name,e in dict(zero=a.zero,zero2=a.zero2,range=a.range,polar=-np.hypot(a.odd,s)).items():
        h=s-e
        for k,v in dict(sym=e+B*h,shrink=s-(1-B)*h.clip(lower=0),rev=e+B*h.clip(lower=0),signed=e+B*abs(h),low=e+(2*a.up_low-1)*h,high=e+(2*a.up_high-1)*h).items():
            q[name+k]=v
    for name,x in dict(vol=['span'],scale=['iqr'],odd=['odd_power'],mix=['span','odd_power'],lag=['persistent','pastabs'],intra=['intra'],shape=['gradient','odd_power']).items():
        u=a[x].to_numpy(copy=True)
        u-=u[:n].mean(0)
        fit=np.linalg.lstsq(u[:n],z.iloc[:n].to_numpy(),rcond=None)[0]
        h=u@fit
        q['reg_'+name]=s-h
        q['regDir_'+name]=s-h+B*h
    return pd.DataFrame(q)
def run():
    a,l=raw()
    metrics(a,l).to_csv(D/'component_check.csv')
    q=scores(a,49)
    m=metrics(q,l)
    m.to_csv(D/'screen.csv')
    print(m.loc[['V174','V177','zerosym','zerohigh','lineardirect','zero2sym']+list(m.index[-14:]),['main','off','farTr','cross','val','extTr','extVa','shift','valHigher']].round(4).to_string())
    out=[]
    for n in [49,99,149,199,249]:
        v=metrics(scores(a,n),l)
        out.append(v[['val','extVa','cross','valHigher','shift']].assign(n=n))
    pd.concat(out).to_csv(D/'reference_sensitivity.csv')
if __name__=='__main__':
    with threadpool_limits(1):run()
