"""Market-level shifts vs dispersion. Allocate one unit per distinct return."""
from extremes_v197 import Study,setup,tags,Path,np,pd,threadpool_limits,summarize,aux
from manual_v174 import rank
C=Path('Results/V200');D=Path('Results/V201')
def credit(c,t):
    _,idx,f=np.unique(c,return_inverse=True,return_counts=True)
    w=1/f[idx]
    q=rank(t)
    # Center group totals if a tie straddles the median.
    s=np.sign(q)
    sign=s-s.mean()
    h=w.mean()
    gap=sign@w/len(c)
    assert abs(h-len(f)/len(c))<1e-14
    # Remove differences in return-rank composition within 20 bins.
    r=np.minimum(19,((rank(c)+.5)*20).astype(int))
    mid=np.bincount(r,weights=w)/np.bincount(r)
    adj=sign@(w-mid[r])/len(c)
    return dict(total=h,low=h-gap,high=h+gap,gap=gap,adjusted=adj)
def raw():
    rows=[]
    for split in ['Train','Validation']:
        p=pd.read_parquet(split+'.parquet',columns=['date_enc','feature011','feature013','up_lag0'])
        for day,g in p.groupby('date_enc'):
            t,c,u=g.iloc[:,1:].to_numpy(float).T
            assert np.isfinite(t+c+u).all()
            z=credit(c,t)
            use=(c!=0)&(t!=0)&(u>=0)
            flat=c[use&(u==0)].max()
            clean=use&(c!=flat)
            b=credit(c[clean],t[clean])
            rows.append(dict(day=day,**z,clean=b['total'],low_clean=b['low'],high_clean=b['high']))
    a=pd.DataFrame(rows).set_index('day')
    assert np.isfinite(a.values).all()
    a.to_csv(D/'credit.csv')
    return a
def pct(x):
    r=np.sort(x.iloc[:49])
    return (np.searchsorted(r,x,'left')+np.searchsorted(r,x,'right')+1)/50-1
def tests(h,data):
    m=h.M;r=h.r;k=h.ab
    old=aux(h,*data[:2])['mean19']
    # All centers are in units of 2/sqrt(n-1).
    yield 'level2',2*h.mean,h.dev
    yield 'simple',m/2,r
    yield 'simple_center_only',m/2,1e-7*r/h.unit[h.j]
    yield 'stock_only',np.zeros(len(m)),r
    yield 'simple19',old/2,r
    yield 'extra19',h.mean+k*old,h.dev
    yield 'extra_sync',h.mean+k*(m-old),h.dev
    yield 'unbounded',np.arctanh(m)/2,r
    yield 'sign',np.sign(m)/2,r
    yield 'simple_half',m/4,r
def run():
    data=setup();rawq=raw()
    np.testing.assert_allclose(rawq.total,data[1].distinct,atol=1e-14,rtol=0)
    np.testing.assert_allclose(rawq.clean,data[1].clean,atol=1e-14,rtol=0)
    q=rawq.apply(pct);q.to_csv(D/'signals.csv')
    a=[];b=[];buf={}
    for tag in tags:
        h=Study(tag,data)
        for name,center,dev in tests(h,data):
            z=h.compute(center,dev,tag in ['100','validation'] or name in ('level2','simple'))
            a.append(dict(name=name,tag=tag,**h.report(z)))
            if tag=='early':buf[name]=z
        for k,s in q.loc[h.d].items():
            for sign in ([1,-1] if k in ['total','gap','adjusted'] else [1]):
                c=h.mean+h.ab*sign*s.to_numpy()
                z=h.compute(c,h.dev,tag in ['validation'])
                name=k if sign==1 else k+'_neg'
                b.append(dict(name=name,tag=tag,**h.report(z)))
                if tag=='early':buf[name]=z
        print(tag,flush=True)
    summarize(a,C);summarize(b,D)
    np.savez_compressed(D/'early.npz',**buf)
if __name__=='__main__':
    with threadpool_limits(1):run()
