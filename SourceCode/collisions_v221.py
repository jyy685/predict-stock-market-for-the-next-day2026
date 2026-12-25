"""Same-day collision accounting, no labels. Run in project directory."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from grid_v19 import snapshot
from price_v14 import raw
from score_day_v216 import market_stats
D=Path('Results/V221')
CATS=['fill','zero','same','ratio','round','unknown']
def one(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    q,_=snapshot(g)
    assert np.array_equal(g.sample_id,q.sample_id)
    den=q.den.to_numpy(np.int64);p=q.prev.to_numpy(np.int64)
    c=g.feature013.to_numpy(float);t=g.feature011.to_numpy(float);n=len(c)
    T=(rankdata(t)-.5)/n-.5
    u=g.up_lag0.values
    z=c[(c!=0)&(t!=0)&(u==0)].max()
    _,i,cnt=np.unique(c,return_inverse=True,return_counts=True)
    count=cnt[i];w=1./count
    ok=(p>0)&(den>0)
    unit=np.gcd(den,p).clip(1)
    def freq(*cols):
        _,j,b=np.unique(np.column_stack([i,*cols]),axis=0,return_inverse=True,return_counts=True)
        return np.where(ok,b[j]-1,0)
    same=freq(p,den)
    rat=freq(p//unit,den//unit)
    valid=ok*(np.bincount(i,weights=ok)[i]-1)
    avail=(c!=0)&(c!=z)
    parts=dict(fill=(count-1)*(c==0),zero=(count-1)*(c==z),same=same*avail,
               ratio=(rat-same)*avail,round=(valid-rat)*avail,unknown=(count-1-valid)*avail)
    assert min(v.min() for v in parts.values())>=0 and np.array_equal(sum(parts.values()),count-1)
    S=np.sign(T);S-=S.mean()
    bin=(20*(rankdata(c)*2-1)//(2*n)).astype(int)
    def center(x):
        return x-(np.bincount(bin,weights=x)/np.maximum(1,np.bincount(bin)))[bin]
    R=(rankdata(c)-.5)/n-.5
    def stats(f):
        e=center(f)
        return np.array([f.mean()+S@f/n,S@e/n,T@e/n])
    a=market_stats(c,t)
    out=dict(zip(['X','H','A','C'],a))
    assert np.max(abs(stats(w)-a[1:]))<1.e-12
    tail=ok&(np.abs(np.abs(den/np.maximum(1,p)-1)-.10)<=.001)
    out.update(n=n,resolved=ok.sum(),groups=len(cnt),pairs=(count-1).sum()/2,loss=n-len(cnt),
        pseudo_zero=((c==z)&ok).sum(),zero_match=((c==z)&ok&(den==p)).sum(),
        max_count=cnt.max(),tail_n=tail.sum(),tail_pairs=(count[tail]-1).sum()/2,
        breadth=u[u>=0].mean(),wing=np.corrcoef(R,T)[0,1],mode_share=cnt.max()/n)
    h=np.zeros(3)
    for k,v in parts.items():
        l=v*w;out[k+'_pairs']=v.sum()/2;out[k+'_loss']=l.sum()
        e=stats(-l);h+=e
        for name,num in zip(['H','A','C'],e):out[k+'_'+name]=num
        out[k+'_imb']=np.sign(c-z)@l/n
    np.testing.assert_allclose(h+[1,0,0],a[1:],atol=1e-12)
    for key,v in [('same',same),('ratio',rat-same),('round',valid-rat)]:
        out[key+'_tail']=np.sum(v*tail*avail)/2
    return out
def run(split):
    df=raw(split);rows=[]
    for day,g in df.groupby('date_enc'):
        rows.append(dict(day=day,**one(g)))
        if day%50==0:print(day,flush=True)
    t=pd.DataFrame(rows).set_index('day');t.to_csv(D/(split+'.csv'),float_format='%.17g')
    s=t.sum()
    print(s[['n','resolved','pairs','loss','pseudo_zero','zero_match','tail_pairs']])
    info=pd.DataFrame([dict(key=k,pairs=s[k+'_pairs'],pair_share=s[k+'_pairs']/s.pairs,
                            loss=s[k+'_loss'],loss_share=s[k+'_loss']/s.loss,
                            Amean=t[k+'_A'].mean(),Cmean=t[k+'_C'].mean(),Csd=t[k+'_C'].std(),
                            Ccorr=t[k+'_C'].corr(t.C)) for k in CATS])
    print(info.round(6).to_string(index=False))
    info.to_csv(D/(split+'_mix.csv'),index=False)
if __name__=='__main__':
    with threadpool_limits(1):
        for s in ['Train','Validation']:run(s)

