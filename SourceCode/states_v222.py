"""Explore Train only; no web access. Predictions use only current snapshot and fixed reference."""
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from pathlib import Path
from threadpoolctl import threadpool_limits
from audit_v206 import pred
from confidence_v191 import draw,matrix
D=Path('Results/V222')
TRAIN=['100','150','200','offset_75','offset_125','offset_175','frozen','early']
def read(validation=False):
    splits=['Train']+(['Validation'] if validation else [])
    z=pd.concat([pd.read_csv('Results/V221/'+s+'.csv',index_col=0,float_precision='round_trip') for s in splits])
    a=pd.concat([pd.read_parquet(s+'.parquet',columns=['date_enc','Stk_enc','label','up_lag0']) for s in splits]).sort_values(['date_enc','Stk_enc'])
    f=pd.concat([pd.read_csv(f'Results/V{n}/features.csv',index_col=0).mean4 for n in ([109,115] if validation else [109])])
    return z,a,f
def daily(z,m):
    def pct(s):
        a=np.asarray(s);return np.sign(a[:,None]-a[:49]).sum(1)/50
    x=z.X.values
    anchor=np.median(x[:49])
    w=1/np.sqrt(z.n.values-1)
    xf=pct(x)
    X=x-anchor
    H,A,C=map(pct,[z.H,z.A,z.C])
    M=np.tanh(2*m)
    adjust=w*(M+(H+A+C-xf)/4)
    B=X+adjust
    scores=dict(V216=B,V205=X+w*(M+(H+A)/4),V220=.5*X+w*(M+(H+A)/4),half=.5*X+adjust,three_quarters=.75*X+adjust)
    # Keep X or shrink it by up to one half around the historical median.
    sig=z.breadth.values*2-1
    gates=dict(wing=abs(z.wing.values),breadth=abs(sig),repeat=z.loss/z.n,
        dilute=z['round_loss']/z.loss,flat=z.zero_loss/z.n,ratio=z.ratio_loss/z.n,
        clash=-np.sign(X)*M,magnitude=abs(X),density=z.pairs/z.n)
    for name,raw in gates.items():
        g=(1+pct(raw))/2 if name!='clash' else (1+raw)/2
        scores[name]=B-.5*X*g
        scores[name+'_rev']=B-.5*X*(1-g)
    # Preserve the same X level, adjust only width of stock distribution and secondary shift.
    # Test if each part of the equal-return correction carries incremental information.
    for key in ['zero','same','ratio','round','unknown']:
        c=z[[key+'_'+k for k in 'HAC']].values
        full=z[['H','A','C']].values
        for name,values in [('only_',c),('without_',full-c)]:
            scores[name+key]=X+w*(M+(sum(pct(v) for v in values.T)-xf)/4)
    scores['no_repeat']=X+w*(M-xf/4)
    scores['no_M']=B-w*M
    for k in ['round','ratio','same']:
        signed=pct(z[k+'_imb'])
        for direction in [-1,1]:
            scores[k+str(direction)]=B+direction*w*signed/2
    return scores
def panel(data,tag):
    z,a,f=data
    if tag=='early' and len(z)==250:
        with np.load('outputs/v21/early.npz') as cache:
            use=cache['date']<250
            d=cache['date'][use];y=cache['label'][use];stock=cache['V19'][use]
        sub=a.loc[a.date_enc>=50]
        np.testing.assert_array_equal(d,sub.date_enc);np.testing.assert_array_equal(y,sub.label)
        grp=pd.Series(stock).groupby(d)
        size=grp.transform('size').values
        w=1/np.sqrt(size-1);v=(2*grp.rank().values-1)/size-1
        sync=np.array([.30*np.sign(fi-f.values[:49]).sum()/50 if abs(bi-.5)>.3 else 0. for fi,bi in zip(f.values,z.breadth.values)])
        m=grp.transform('mean').values+sync[d]
    else:
        d,y,_,X,v,m,w=pred(a,f,z.breadth,z.X.values,tag)
    days,j,n=np.unique(d,return_inverse=True,return_counts=True)
    p=np.bincount(j,weights=y).astype(np.int64)
    den=np.outer(p,n-p)
    o=np.lexsort((v,d));starts=np.r_[0,n.cumsum()]
    M=np.zeros(len(z));M[days]=m[starts[:-1]]
    return days,j[o],y[o].astype(np.int64),v[o]*w[o],p,den,starts,p/n,daily(z,M)
def auc(T,den,k=None):
    if k is None:return T.sum()/den.sum()
    return T[k].sum()/den[k].sum() if den[k].sum()>0 else np.nan
def extreme(s,r,t=.2):
    a=s[r>=1-t];b=s[r<=t]
    return np.mean((np.sign(a[:,None]-b)+1)/2) if len(a)*len(b) else np.nan
def run():
    data=read()
    ref=pd.read_csv('Results/V220/windows.csv',index_col=0)
    rows=[];risk=[];details=[]
    for tag in TRAIN:
        days,j,y,l,p,den,starts,rate,models=panel(data,tag)
        if tag=='early':
            # Only first 200 evaluation dates (50-249)
            size=200
            draws={k:draw(np.ones(size),k,4096,221+k,g=12) for k in [5,16]}
        for name,allsc in models.items():
            s=allsc[days];score=(s[j]+l).astype(float)
            T=matrix(score,y,starts,p)
            a=auc(T,den)
            if name=='V216':
                assert abs(a-ref.at['smooth_X',tag] if tag!='early' else a-roc_auc_score(y,score))<1e-10
                R=T.copy();base=s.copy()
            if tag=='early':
                T=T[:size,:size];dd=den[:size,:size];r=rate[:size];a=auc(T,dd)
                for num,ix in draws.items():
                    def ts(z):return z[ix[:,:,None],ix[:,None,:]].sum((1,2))
                    aa=ts(T)/ts(dd);bb=ts(R)/ts(dd)
                    for cut in ([0,.65] if num==5 else [0]):
                        gain=(aa-bb)[bb>=cut]
                        risk.append(dict(name=name,num=num,cut=cut,mean=gain.mean(),win=(gain>0).mean(),p05=np.quantile(gain,.05),drop=(gain<-.01).mean()))
                for t in [.15,.20,.25]:
                    dist=np.abs(np.subtract.outer(np.arange(size),np.arange(size)))>=12
                    sel=((r[:,None]>=1-t)&(r[None,:]<=t))
                    k=dist&(sel|sel.T)
                    details.append(dict(name=name,threshold=t,n=int(k.sum()/2),dayAUC=extreme(s[:size],r,t),weighted=auc(T,dd,k),gain=auc(T,dd,k)-auc(R[:size,:size],dd,k)))
                rate1=r;s1=s[:size]
            else:rate1=rate;s1=s
            rows.append(dict(tag=tag,name=name,auc=a,ext=extreme(s1,rate1)))
        print(tag,flush=True)
    q=pd.DataFrame(rows);q.to_csv(D/'folds.csv',index=False)
    r=pd.DataFrame(risk);r.to_csv(D/'risk.csv',index=False)
    t=pd.DataFrame(details);t.to_csv(D/'extremes.csv',index=False)
    a=q.pivot(index='name',columns='tag',values='auc')
    a=a-a.loc['V216']
    w=a[['100','150','200']].copy()
    w['main']=w.mean(axis=1)
    w['off']=a[['offset_75','offset_125','offset_175']].mean(axis=1)
    w['frozen']=a.frozen;w['early']=a.early
    for th in [.15,.20,.25]:w['ext'+str(th)]=t[t.threshold==th].set_index('name').gain
    w['strong']=r[r.cut==.65].set_index('name')['mean']
    w['win16']=r[r.num==16].set_index('name').win
    w=w.sort_values('main',ascending=False);w.to_csv(D/'summary.csv')
    print(w.round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

