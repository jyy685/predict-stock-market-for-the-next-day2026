"""Daily lattice collisions and scale-free shape. No labels in feature generation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from price_v14 import spacing
from stat_v135 import labels,auc
OUT=Path('Results/V143')
KEY=['date_enc','Stk_enc','sample_id']
FIELDS=['feature%03d'%i for i in [1,2,3,11,12,13,14]]
LAGS=['up_lag%d'%i for i in range(5)]
FIXED=['low.div','low.s8','low.shape','low.iqr','low.distinct','turn.div','move.medabs']
def load(split):
    assert split in ('Train','Validation')
    raw=pd.read_parquet(split+'.parquet',columns=KEY+FIELDS+LAGS).sort_values(KEY[:2]).reset_index(drop=True)
    for path,cols in [('v14/'+split+'_features',['v_ret','v_range','v_gap','v_intra','v_missing','v_bounce','v_pullback']),
                    ('v19/'+split+'_node',['turn_grid','liq_grid','tick_log','tick_unresolved'])]:
        z=pd.read_parquet('outputs/'+path+'.parquet',columns=KEY+cols)
        for k in KEY:np.testing.assert_array_equal(raw[k],z[k])
        for k in cols:raw[k]=z[k].to_numpy()
    assert not raw.duplicated(KEY[:2]).any() and raw[FIELDS].notna().all().all()
    return raw
def inputs(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    valid=g[FIELDS].ne(0).all(axis=1)&g.v_missing.eq(0)&g.up_lag0.ge(0)
    a=g[valid]
    assert len(a)>.90*len(g)
    check={'n':len(g),'used':len(a),'lagmiss':(g.up_lag0<0).sum(),'fills':(~g[FIELDS].ne(0).all(axis=1)).sum()}
    grids=[]
    for col,other in [('feature011','turn_grid'),('feature014','liq_grid'),('feature013',None)]:
        v=a[col].to_numpy(float)
        step,ok=spacing(v-v[np.argmin(abs(v))])
        ix=np.rint((v-v.min())/step).astype(int)
        check[col+'_align']=ok
        check[col+'_merged']=len(np.unique(v))-len(np.unique(ix))
        if other:
            tmp=np.rint(np.expm1(a[other].to_numpy(float)))
            check[col+'_errors']=np.count_nonzero(ix!=(tmp-tmp.min()))
        assert ok>.99
        grids.append(ix)
    return a,*grids,check
def collisions(x,b):
    # Ordered pairs, excluding self. For random offsets into bins of width w,
    # two grid points distance j apart collide with probability (1-j/w)+.
    n=len(x)
    c=np.bincount(x)
    counts=c[c>0]
    total=n*(n-1)
    hits=c@(c-1)
    assert hits>0
    dif=np.array([c[j:]@c[:-j] for j in range(1,32)],float)
    div=total/hits
    def width(w):
        return w*total/(hits+2*dif[:w-1]@(1-np.arange(1,w)/w))
    a,m,d=np.quantile(x,[.25,.5,.75])
    gap=d-a
    mass=c[x]-1
    other=counts[counts!=counts.max()]
    u=other.sum()
    assert gap>0
    return dict(div=div,distinct=len(counts)/n,single=(counts==1).sum()/n,
        rare=(counts<=2).sum()/len(counts),iqr=gap,s8=width(8),s32=width(32),
        near=total/max(1,2*dif[:4].mean()),excess=hits/max(1,dif[:4].mean()),shape=div/gap,
        shape8=width(8)/gap,clump=width(32)/width(8),tail=(d+a-2*m)/gap,
        notop=u*(u-1)/max(1,other@(other-1)),up=(b@mass)/hits-b.mean(),
        trend=np.mean((mass==0)*(b-b.mean())),scale=np.log(div)-np.log(width(32)))
def snapshot(g):
    a,t,l,r,check=inputs(g)
    b=a.up_lag0.to_numpy(float)
    low=t<=np.median(t)
    z={}
    for group,v,i in [('low',l,low),('active',l,~low),('liq',l,slice(None)),('turn',t,slice(None)),('move',r,slice(None))]:
        z.update({group+'.'+k:u for k,u in collisions(v[i],b[i]).items()})
    z['move.medabs']=np.median(abs(a.v_ret.to_numpy(float)))
    c=g.loc[g.feature011<=g.feature011.median(),'feature014'].value_counts().to_numpy()
    z['low.raw']=-(c@c)/float(c.sum()**2)
    check['low_n']=low.sum()
    return z,check
def make(split):
    rows=[];checks=[]
    for day,g in load(split).groupby('date_enc'):
        f,c=snapshot(g)
        rows.append(dict(date_enc=day,**f))
        checks.append(dict(date_enc=day,**c))
    r=pd.DataFrame(rows).set_index('date_enc')
    assert np.isfinite(r.to_numpy()).all()
    r.to_csv(OUT/(split+'.csv'))
    c=pd.DataFrame(checks).set_index('date_enc')
    c.to_csv(OUT/(split+'_audit.csv'))
    print(c.agg(['min','max','sum']).T)
    return r
def read(path):return pd.read_csv(path,index_col=0,float_precision='round_trip')
def far(x,p,n,gap=12,upto=999):
    i,j=np.triu_indices(len(p),gap)
    mask=j-i<=upto
    i,j=i[mask],j[mask]
    w=p[i]*n[j]-p[j]*n[i]
    den=(p[i]*(n[j]-p[j])+p[j]*(n[i]-p[i])).sum()
    return .5+.5*(w@np.sign(x[i]-x[j]))/den
def lock(f,out,fixed):
    y=labels('Train')
    assert f.index.equals(y.index) and f.columns.is_unique
    x=f.to_numpy(float)
    p,n=y.to_numpy(float).T
    def test(a,b):return far(x[a:b],p[a:b],n[a:b])
    s=pd.DataFrame(dict(first=test(0,99),second=test(100,149)),index=f.columns)
    s['direction']=np.where(s['first']>.5,1,-1)
    s['quality']=np.minimum(abs(s['first']-.5),(s.second-.5)*s.direction)
    s['family']=s.index.str.split('.').str[0]
    active=s[~s.index.isin(['low.raw'])&(s.quality>0)]
    pick=active.sort_values('quality',ascending=False,kind='stable').drop_duplicates('family')
    chosen=pd.concat([pd.DataFrame(dict(direction=1,source='fixed'),index=fixed),pick[['direction']].assign(source='prefix')])
    chosen=chosen.reset_index(names='field').drop_duplicates(['field','direction'])
    chosen.to_csv(out/'lock.csv',index=False)
    s['late']=test(150,250)
    s['train12']=test(0,250)
    s['train50']=far(x,p,n,50)
    s['signedLate']=.5+(s.late-.5)*s.direction
    s['signed12']=.5+(s.train12-.5)*s.direction
    s.to_csv(out/'search.csv')
    print(s.loc[chosen.field].round(5).to_string())
    print('descriptive only',s.nlargest(5,'signed12').round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):lock(make('Train'),OUT,FIXED)


