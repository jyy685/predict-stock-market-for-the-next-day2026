from extremes_v197 import Study,setup,tags,Path,np,pd,threadpool_limits,summarize
from credit_v201 import pct
from stress_v202 import stress
from scipy.stats import rankdata
U=Path('Results/V203');V=Path('Results/V204');W=Path('Results/V205')
def residual(c,t,k,continuous=False,legacy=False):
    # Demean both credit and turnover score inside each rank band.
    z=pd.Series(c)
    a=(z.rank(method='average').to_numpy()-.5)/len(c)
    b=(rankdata(t)-.5)/len(c)-.5
    if not continuous:b=np.sign(b)
    w=1/z.map(z.value_counts()).to_numpy()
    ix=np.floor(k*((a-.5)+.5)).astype(int) if legacy else ((2*rankdata(c)-1).astype(int)*k)//(2*len(c))
    def adjust(d):return d-pd.Series(d).groupby(ix).transform('mean').values
    return np.mean(adjust(b)*adjust(w))
def features():
    rows=[]
    for split in ['Train','Validation']:
        f=pd.read_parquet(split+'.parquet',columns=['date_enc','feature013','feature011','up_lag0'])
        for i,g in f.groupby('date_enc'):
            c,t,u=g.iloc[:,1:].to_numpy(float).T
            b=(c!=0)&(t!=0)&(u>=0)
            clean=b&(c!=c[b&(u==0)].max())
            val,cnt=np.unique(c,return_counts=True);nomode=c!=val[cnt.argmax()]
            z={f'bin{k}':residual(c,t,k) for k in [10,20,40]}
            rows.append(dict(day=i,**z,legacy=residual(c,t,20,legacy=True),clean20=residual(c[clean],t[clean],20),nomode=residual(c[nomode],t[nomode],20),
                smooth=residual(c,t,20,True)))
    a=pd.DataFrame(rows).set_index('day')
    original=pd.read_csv('Results/V201/credit.csv',index_col=0,float_precision='round_trip')
    np.testing.assert_allclose(a.legacy,original.adjusted,atol=1e-13,rtol=0)
    a.to_csv(U/'raw.csv')
    q=a.apply(pct)
    old=pd.read_csv('Results/V201/signals.csv',index_col=0)
    np.testing.assert_allclose(q.legacy,old.adjusted,atol=1e-13,rtol=0)
    q['high']=old.high
    q['blend']=(old.high+q.bin20)/2
    q.to_csv(U/'percentile.csv')
    return q
def models(h,q):
    m=h.M
    for k in ['legacy','bin10','bin20','bin40','smooth','nomode','clean20']:
        yield 203,k,h.mean+h.ab*q[k].values,h.dev
    for k in ['high','bin20','blend']:
        yield 204,'add_'+k,m/2+q[k].values/4,h.r
    yield 204,'simple',m/2,h.r
    fast=m/(1+m*m)
    yield 205,'double',fast,h.r
    yield 205,'double_blend',fast+q.blend.values/4,h.r
    yield 205,'sign_blend',np.sign(m)/2+q.blend.values/4,h.r
def run():
    data=setup();q=features()
    tables={203:[],204:[],205:[]};buf={}
    for tag in tags:
        h=Study(tag,data)
        for ver,name,c,d in models(h,q.loc[h.d]):
            z=h.compute(c,d,tag in ['validation','150'])
            tables[ver].append(dict(name=name,tag=tag,**h.report(z)))
            if tag=='early':buf[name]=z
        print(tag,flush=True)
    for dest,rows in zip([U,V,W],tables.values()):summarize(rows,dest)
    with np.load('Results/V201/early.npz') as old:
        np.testing.assert_array_equal(buf['legacy'],old['adjusted'])
        np.testing.assert_array_equal(buf['simple'],old['simple'])
        buf['sign']=old['sign']
    np.savez_compressed(W/'early.npz',**buf)
    stress(h,buf,W,'simple')
if __name__=='__main__':
    with threadpool_limits(1):run()
