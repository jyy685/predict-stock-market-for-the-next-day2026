"""Same-session state proxies. Feature construction uses no labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from lattice_v143 import load,LAGS,FIELDS,read,labels,far
from diagnose_v156 import utility,choice,branches,mix,weight
OUT=Path('Results/V157')
PRIMARY=['span','path','true','spectral']
def snap(g):
    good=g[FIELDS].ne(0).all(axis=1)&g.v_missing.eq(0)&g.up_lag0.ge(0)
    x=g.loc[good]
    r,o0,up,down,amp=x[['v_ret','v_gap','v_pullback','v_bounce','v_range']].to_numpy(float).T
    close=1+r
    op=1+o0
    hi=close+up
    low=close-down
    ok=(abs(o0)<.14999)&(abs(r)<.14999)&(amp<.29999)&(op<=hi+2e-5)&(op>=low-2e-5)&(low>0)
    h,l,o,c=[np.log(a[ok]) for a in (hi,low,op,close)]
    ran=h-l
    true=np.maximum(h,0)-np.minimum(l,0)
    body=c-o
    rs=np.maximum((h-o)*(h-c)+(l-o)*(l-c),0)
    path=np.sqrt(rs+o**2)
    drift=np.sqrt(o**2+body**2)
    mid=(h+l)*.5
    med=np.median
    width=lambda u:np.ptp(np.quantile(u,[.25,.75]))
    sign=x[LAGS].to_numpy(float)
    y=2*sign[(sign>=0).all(1)]-1.
    gram=y.T@y/len(y)
    eig=np.linalg.eigvalsh(gram)
    bias=y.mean(0)
    # Sum of squares decomposes into a common mean and residual variance.
    shock=(np.mean(c)**2)/np.mean(c*c)
    hiq=np.quantile(ran,.75)
    q=x.feature011.to_numpy(float)[ok]
    m=med(q)
    z=dict(span=med(amp),path=med(path),true=med(true),spectral=eig[-1]/eig.sum(),
       shadow=med(np.sqrt(rs)),drift=med(drift),overnight=med(abs(o)),body=med(abs(body)),
       logspan=med(ran),lowq=np.quantile(ran,.25),highq=hiq,tail=hiq/med(ran),
       body_resid=width(body),open_resid=width(o),market=abs(med(c)),midshift=abs(med(mid)),
       tension=width(mid),pressure=med(ran)/width(c),shock=shock,
       location=abs(np.mean((2*c-h-l)/(ran+1.e-6))),nonoverlap=1-np.mean((l<=0)&(h>=0)),
       limit=np.mean(abs(c)>=.09),churn=med(true-abs(c)),prior=np.sqrt(np.mean(bias[1:]**2)),
       broad=abs(bias[0]),burst=abs(bias[0]-bias[1:].mean()),
       motion=np.mean(y[:,1:]*y[:,:-1]),quiet=med(ran[q<=m]),hot=med(ran[q>m]),
       repricing=np.mean(np.sign(body)==np.sign(o)),retrace=med(abs(body)+abs(o)-abs(c)))
    return z,dict(n=len(g),valid=len(x),ohlc=ok.sum(),five=len(y))
def make(split):
    rows=[];checks=[]
    for d,g in load(split).groupby('date_enc'):
        z,c=snap(g)
        rows.append(dict(date_enc=d,**z))
        checks.append(dict(date_enc=d,**c))
    f=pd.DataFrame(rows).set_index('date_enc')
    k=109 if split=='Train' else 115
    a=read(f'Results/V{k}/features.csv')
    for key in ['industry_sync','analyst_sync','shareholder_sync','analyst_change']:
        f[key]=a[key].abs()
    f['liquid']=np.log(read(f'Results/V143/{split}.csv')['low.div'])
    f['turnover']=np.log(read(f'Results/V143/{split}.csv')['turn.div'])
    f['activity']=f.liquid+f.turnover
    f['mirror']=read(f'Results/V146/{split}.csv')['w1.expected_cos']
    assert np.isfinite(f.to_numpy()).all()
    f.to_csv(OUT/(split+'_features.csv'))
    pd.DataFrame(checks).to_csv(OUT/(split+'_audit.csv'),index=False)
    return f
def screen():
    f=make('Train')
    base=f[['mirror','activity']].rename(columns={'activity':'Q'})
    f=f.drop(columns='mirror')
    p,n=labels('Train').to_numpy(float).T
    tab=pd.DataFrame(index=f.columns)
    for a,b,k in [(50,150,'dev'),(150,250,'late'),(50,250,'train')]:
        ds=np.arange(a,b)
        m,q=branches(base,50,ds)
        w=weight(f.iloc[:49],f.loc[ds])
        s=mix(m,q,w)
        u=utility(ds,m,q,p[ds],n[ds])
        tab[k]=far(s,p[ds],n[ds])
        tab['hit_'+k],tab['loss_'+k]=choice(w,u)
        tab['mass_'+k]=w.mean(0)
        if k=='dev':
            picked=list(dict.fromkeys(PRIMARY+[tab.dev.idxmax(),tab.loss_dev.idxmin()]))
            pd.Series(picked,name='field').to_csv(OUT/'lock.csv',index=False)
    tab.to_csv(OUT/'train_screen.csv')
    print('chosen',picked)
    print(tab.loc[picked].round(5).to_string())
    print(tab.nlargest(6,'train').round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):screen()

