"""Offset evaluation, market-only ablations and cross-period checks."""
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from verify_v136 import ref,labels
from lattice_v143 import read,auc
from state_v151 import data
from ties_v154 import extend
OUT=Path('Results/V155')
def components(f,days,origin,method):
    tr=f.iloc[:origin-1]
    assert tr.index.max()<=days[0]-2
    z=f.loc[days]
    a,b=tr.span.quantile([.75,.95])
    w=((z.span.to_numpy()-a)/(b-a)).clip(0,1)
    vals=[]
    for col in ['mirror','Q']:
        h=tr[col].to_numpy()
        r=z[col].to_numpy()
        if method=='interp':u=extend(h,r)
        elif method=='cauchy':
            u=np.arctan((r-np.median(h))*2/np.ptp(np.quantile(h,[.25,.75])))/np.pi
        else:raise ValueError(method)
        vals.append(u)
    return *vals,w
def run():
    f=data()
    p,n=pd.concat([labels(s) for s in ['Train','Validation']]).to_numpy(float).T
    raw=pd.read_parquet('Validation.parquet',columns=['date_enc','label'])
    cols=[];rows=[];checks=[]
    for method in ['interp','cauchy']:
        for origin in [75,100,125,150,175,200,250]:
            tag='long_validation' if origin==250 else (str(origin) if origin%50==0 else 'offset_'+str(origin))
            t=ref(tag)
            days=t.days
            assert days[0]==origin
            x,y,w=components(f,days,origin,method)
            h=(1-w)*x+w*y
            if origin%50==0:
                table='validation' if origin==250 else tag
                np.testing.assert_allclose(h,read(f'Results/V154/{table}.csv')[method],atol=1.e-12,rtol=0)
            val=auc(h,p[days],n[days])[0]
            if origin==250:
                check=roc_auc_score(raw.label,raw.date_enc.map(pd.Series(h,index=days)))
                np.testing.assert_allclose(val,check,rtol=0,atol=1.e-12)
            cols.append(dict(method=method,start=origin,fold='validation' if origin==250 else ('main' if origin%50==0 else 'offset'),
                            auc=val,base=t.complete()[0],delta=val-t.complete()[0]))
        t=ref('long_early')
        ds=t.days
        x,y,w=components(f,ds,50,method)
        z=(1-w)*x+w*y
        np.testing.assert_allclose(z,read('Results/V154/early.csv')[method],atol=1.e-12,rtol=0)
        mask=abs(ds[:,None]-ds[None,:])>=12
        den=mask*t.den
        base=mask*t.wins[0]
        period=(ds[:,None]>=250).astype(int)+(ds[None,:]>=250).astype(int)
        def delta(u):return den*(.5+.5*np.sign(u[:,None]-u[None,:]))-base
        d=delta(z)
        diff=d.sum()/den.sum()
        np.testing.assert_allclose(diff,read('Results/V154/comparison.csv').loc[method,'delta_whole'],atol=1.e-12,rtol=0)
        shifted=[]
        for k in range(1,len(w)):
            alt=np.roll(w,k)
            shifted.append(delta(x*(1-alt)+y*alt).sum()/den.sum())
        r=dict(method=method,delta=diff,constant=delta(x*(1-w.mean())+y*w.mean()).sum()/den.sum(),
               equal=delta((x+y)/2).sum()/den.sum(),beat=sum(i>=diff for i in shifted))
        for j,m in enumerate(['train','cross','validation']):r[m]=d[period==j].sum()/den.sum()
        for a in range(50,275,25):
            ok=(ds<a)|(ds>=a+25)
            h=np.ix_(ok,ok)
            rows.append(dict(method=method,dropped=a,diff=d[h].sum()/den[h].sum()))
        rng=np.random.default_rng(155)
        counts=np.repeat(rng.multinomial(9,[1/9]*9,size=4096),25,axis=1).astype(float)
        score=((counts@d)*counts).sum(1)/((counts@den)*counts).sum(1)
        r['q05'],r['q95']=np.quantile(score,[.05,.95])
        r['win']=(score>0).mean()
        checks.append(r)
    q=pd.DataFrame(cols)
    q.to_csv(OUT/'offset.csv',index=False)
    print(q.round(6).to_string(index=False))
    print(q.groupby(['method','fold']).delta.mean())
    for c,k in [(checks,'audit'),(rows,'delete')]:
        u=pd.DataFrame(c)
        print(u.round(6).to_string(index=False))
        u.to_csv(OUT/(k+'.csv'),index=False)
    versions=[147,148,149,150,151,153,154]
    allrows=[]
    for k in versions:
        z=read(f'Results/V{k}/comparison.csv')
        z.insert(0,'version',k)
        z.index.name='key'
        allrows.append(z)
    full=pd.concat(allrows)
    full.to_csv(OUT/'overview.csv')
    print(len(full),'rows;',full.pass_all.sum(),'passes')
if __name__=='__main__':
    with threadpool_limits(1):run()

