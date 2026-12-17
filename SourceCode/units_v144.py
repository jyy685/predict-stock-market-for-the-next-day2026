"""Comparable daily units from discrete quote, turnover and impact scales."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from lattice_v143 import load,inputs,OUT as GRID,read,lock
OUT=Path('Results/V144')
FIXED=['width.relative','range.ind','tick.med','cost.med','cost.relative','product.turn']
def snapshot(g,f):
    a,t,l,r,_=inputs(g)
    size,ret,span,gap,intra,flag,logp,missing,hi,lo=a[['feature012','v_ret','v_range','v_gap','v_intra','up_lag0',
                     'tick_log','tick_unresolved','v_pullback','v_bounce']].to_numpy(float).T
    # Unclipped lattice return in approximate 1e-5 increments; reference is the last non-up point.
    x=r-r[flag==0].max()
    u=abs(x)
    assert np.median(abs(ret*1.e5-x))<.1
    width=lambda x:np.ptp(np.quantile(x,[.25,.75]))
    med=np.median
    m=med(u)
    w=width(x)
    tr=t+30
    li=l+1
    cap=size-size.min()+.004
    impact=li*tr*cap
    move=(1+u)/impact
    quiet=t<=med(t)
    daily=span*1.e5
    pos=flag==1
    neg=flag==0
    balance=lambda y:med(y[pos])-med(y[neg])
    def side(y):return balance(np.log1p(y))
    z={'width.relative':m/w,'width.body':med(abs(intra))*1.e5/w,'width.mean':u.mean()/w,
       'width.mo':abs(med(x))/w,'width.range':med(daily)/w,'width.center':np.mean(u<=w*.25),
       'width.direction':med(x)/w,'width.cross':np.mean((u>=w)*(2*flag-1)),
       'range.ind':med(u/(daily+1)),'range.market':m/med(daily),'range.open':med(abs(gap))/med(span),
       'range.intra':med(abs(intra))/med(span),'range.close':med((lo-hi)/(span+1.e-5)),
       'range.overnight':med(abs(gap))/(med(abs(intra))+1.e-5),
       'range.side':balance(u/(1+daily)),'range.flat':np.mean((u==0)&(daily>0)),
       'cost.med':med(impact),'cost.relative':med(move),'cost.absolute':m/med(impact),
       'cost.tail':np.quantile(move,.9),'cost.quiet':med(move[quiet]),'cost.active':med(move[~quiet]),
       'cost.rotation':med(move[quiet])/med(move[~quiet]),'cost.ratio':med(daily/impact),
       'cost.side':balance(np.log(move)),'cost.typical':med(impact[quiet]),'cost.adjusted':med(impact/cap),
       'product.turn':f['low.div']*med(tr),'product.iqr':f['low.div']*width(t),
       'product.both':f['low.div']*f['turn.div'],'product.relative':f['low.div']*med(tr)/m,
       'product.cap':f['low.div']*med(tr)*med(cap[quiet]),'product.segment':f['low.div']*med(tr[quiet]),
       'product.active':f['active.div']*med(tr[~quiet])}
    # HHI-rescaled numeric overlap of the positive and negative return magnitudes.
    v=x[(x!=0)&(u<15000)]
    h=np.bincount(abs(v),minlength=15001)
    b=np.bincount(v[v>0],minlength=15001)
    c=h-b
    p=b/b.sum()
    q=c/c.sum()
    z.update({'mirror.cos':p@q/(np.linalg.norm(p)*np.linalg.norm(q)),
          'mirror.diff':np.sum(np.abs(p-q)),'mirror.offset':(p[:-1]@q[1:]+p[1:]@q[:-1])/(2*p@q),
          'mirror.mass':np.minimum(p,q).sum(),'mirror.side':np.log((q@q)/(p@p)),
          'mirror.sign':side(u),'mirror.round':np.mean((v%100)==0),'mirror.price':np.mean((v%10)==0)})
    ok=(missing==0)&(abs(ret)<.14999)
    price=np.rint(np.exp(logp[ok]))
    step=price-np.rint(price/(1+ret[ok]))
    dist=abs(step)
    total=span[ok]*price/(1+ret[ok])
    z.update({'tick.med':med(dist),'tick.width':width(step),'tick.mean':np.minimum(dist,100).mean(),
          'tick.single':np.mean(dist==1),'tick.flat':np.mean(dist==0),'tick.near':np.mean(dist<=2),
          'tick.touch':np.mean(dist==1)/max(.001,np.mean(dist==0)),
          'tick.shape':med(dist)/width(step),'tick.range':med(total),'tick.expect':m*med(price),
          'tick.bias':np.mean((dist<=2)*np.sign(step)),'tick.sharp':med(dist/(1+total))})
    return z
def make(split):
    f=read(GRID/(split+'.csv'))
    z=pd.DataFrame([dict(date_enc=d,**snapshot(g,f.loc[d])) for d,g in load(split).groupby('date_enc')]).set_index('date_enc')
    assert np.isfinite(z.to_numpy()).all()
    z.to_csv(OUT/(split+'.csv'))
    return z
if __name__=='__main__':
    with threadpool_limits(1):lock(make('Train'),OUT,FIXED)

