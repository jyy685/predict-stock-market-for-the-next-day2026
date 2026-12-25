"""Grid sensitivity: select minimum OHLC denominator without testing return compatibility.
The common day-level scale still uses returns. Compute the counterfactual number of
collisions on grids of several widths, conditional on the recoverable non-flat rows."""
from grid_v19 import snapshot,ticks,candle
from price_v14 import estimate,raw
from states_v222 import np,pd,Path,threadpool_limits
D=Path('Results/V223')
def check(g):
    assert 'label' not in g
    a,_=snapshot(g)
    keep=(g[[f'feature{k:03d}' for k in [1,2,3,11,13,14]]]!=0).all(axis=1).to_numpy()
    o,h,l,c,u=g.loc[keep,['feature001','feature002','feature003','feature013','up_lag0']].to_numpy().T
    q=estimate(o,c,u)
    valid,hi,lo,body,*_=candle.geometry(o,h,l)
    d=np.zeros(len(c),dtype=int)
    d[valid]=ticks(-body*q['a'],hi*q['a'],lo*q['a'],np.zeros(len(body)))
    z=np.rint((c-q['r0'])/q['spacing'])
    prev=np.rint(d/(1+z*1.e-5))
    compatible=(d>0)&(abs(d-prev*(1+z*1e-5))<=5.1e-6*prev)
    fixed=a.den.values[keep].astype(int)
    b=a.prev.values[keep].astype(int)
    ok=(fixed>0)&(z!=0)
    sample=ok&compatible&(d==fixed)
    out=dict(rows=len(c),res=ok.sum(),simple=sample.sum())
    for name,sel in [('full',ok),('simple',sample)]:
        i=fixed[sel];j=b[sel];r=(i-j)/j
        def mass(v):return len(i)-len(np.unique(v))
        def pairs(v):
            x=np.unique(v,return_counts=True)[1]
            return (x@(x-1))//2
        out[name+'_pairs']=pairs(z[sel])
        out[name+'_actual']=mass(z[sel])
        out[name+'_exact']=mass(r)
        out[name+'_diff']=pairs(z[sel])-pairs(r)
        for size in [.1,.5,1,2,10]:
            # nearest with ties away from zero
            unit=int(round(1e5/size))
            k=np.sign(i-j)*((2*abs(i-j)*unit+j)//(2*j))
            out[name+'_'+str(size)]=mass(k)
            if size==1:out[name+'_agree']=np.sum(k==z[sel])
    return out
if __name__=='__main__':
    with threadpool_limits(1):
        for name in ['Train','Validation']:
            df=raw(name)
            t=pd.DataFrame([dict(day=day,**check(g)) for day,g in df.groupby('date_enc')]).set_index('day')
            t.to_csv(D/('grid_'+name+'.csv'))
            print(name,t.sum().to_dict(),flush=True)
