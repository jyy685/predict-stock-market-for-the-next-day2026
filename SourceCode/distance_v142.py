"""Multiplicity diagnostic and a decomposition by date-pair distance."""
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from pathlib import Path
from stat_v135 import OUT as HIST,labels
from verify_v136 import ref
OUT=Path('Results/V142')
def read(path):return pd.read_csv(path,index_col=0,float_precision='round_trip')
def standard(x):
    u=rankdata(x,axis=0)-13
    return u/np.maximum(np.linalg.norm(u,axis=0),1e-12)
def run():
    p,n=pd.concat([labels(s) for s in ['Train','Validation']]).to_numpy(float).T
    search=pd.read_csv(HIST/'search.csv')
    div=read('Results/V139/diversity.csv')
    v=pd.concat([read('Results/V140/'+s+'.csv') for s in ['100','150','200','validation']])
    early=read('Results/V140/early.csv')
    np.testing.assert_array_equal(early.loc[v.index],v)
    f=read(HIST/'Train.csv')[search.field]
    # Reconstruct the exact V140 controls on all dates from the fixed random seed.
    from quiet_v140 import snapshot
    rng=np.random.default_rng(140)
    raw=pd.read_parquet('Train.parquet',columns=['date_enc','Stk_enc','feature011','feature014'])
    allq=pd.DataFrame([dict(date_enc=d,**snapshot(g,rng)) for d,g in raw.groupby('date_enc')]).set_index('date_enc')
    np.testing.assert_array_equal(allq.loc[50:],early.loc[:249])
    f=pd.concat([f,div.iloc[:250].add_prefix('parts.'),allq.add_prefix('quiet.')],axis=1)
    assert np.isfinite(f.to_numpy()).all()
    rng=np.random.default_rng(141)
    xs=[];ys=[]
    for i in range(0,250,25):
        j=slice(i,i+25)
        x=standard(f.iloc[j].to_numpy())
        y=standard(p[j]/n[j])
        idx=rng.random((4999,5)).argsort(axis=1)
        ys.append(np.vstack([y,y.reshape(5,5)[idx].reshape(-1,25)]))
        xs.append(x)
    m=np.column_stack(ys)@np.vstack(xs)/10
    k=f.columns.get_loc('parts.quiet')
    np.testing.assert_allclose(m[0,k],pd.read_csv('Results/V141/null.csv').obs.iloc[0],atol=1e-12,rtol=0)
    maxima=abs(m).max(1)
    z=pd.DataFrame(dict(field=f.columns,rho=m[0],absrho=abs(m[0]),p_scan=(maxima[:,None]>=abs(m[0])).mean(0)))
    z=z.sort_values('absrho',ascending=False)
    z.to_csv(OUT/'scan.csv',index=False)
    print(z.head(9).to_string(index=False))
    print(z[z.field=='parts.quiet'])
    rows=[]
    for panel,days in [('train',np.arange(250)),('early',np.arange(50,275)),('early_train',np.arange(50,250))]:
        x=div.quiet.to_numpy()[days]
        den=np.outer(p[days],(n-p)[days])
        delta=np.abs(days[:,None]-days[None,:])
        win=den*(.5+.5*np.sign(x[:,None]-x[None,:]))
        if panel!='train':
            t=ref('long_early')
            r=t.subset(np.isin(t.days,days))
            np.testing.assert_array_equal(den,r.den)
        for a,b in [(1,11),(12,24),(25,49),(50,99),(100,249),(12,249)]:
            keep=(delta>=a)&(delta<=b)
            score=lambda w:w[keep].sum()/den[keep].sum()
            base=score(r.wins[0]) if panel!='train' else np.nan
            rows.append(dict(panel=panel,start=a,end=b,daypairs=int(keep.sum()/2),quiet=score(win),
                            base=base,diff=score(win)-base))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'distance.csv',index=False)
    print(tab.round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()

