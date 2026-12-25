"""Lagged breadth on fixed same-day groups. No next-day data are used in features."""
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from event_v96 import panel as snapshots,valid
D=Path("Results/V231")
G=['O','S','A','B']
LAG=['up_lag'+str(k) for k in range(5)]
def rank(x):return (rankdata(x)-.5)/len(x)
def get_degrees(rel,d,index):
    tab=rel.read_row_group(int(d),columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
    assert (tab['date_enc'].to_numpy()==d).all() and index.is_unique
    cat=tab['relation'].combine_chunks()
    sel=cat.indices.to_numpy()==cat.dictionary.to_pylist().index('analyst')
    i,j=[index.get_indexer(tab[k].to_numpy()[sel]) for k in ['Stk_enc1','Stk_enc2']]
    keep=(i>=0)&(j>=0)
    return np.bincount(np.r_[i[keep],j[keep]],minlength=len(index))
def snapshot(g,rel,levels=(25,)):
    assert 'label' not in g and g.date_enc.nunique()==1
    d=int(g.date_enc.iloc[0])
    u=g.loc[valid(g)&(g[LAG]>=0).all(axis=1)].sort_values('Stk_enc')
    deg=get_degrees(rel,d,pd.Index(u.Stk_enc))
    sz=rank(u.feature012);cov=rank(deg);t=rank(u.feature011)
    y=u[LAG].to_numpy(float)
    l,h,w,ret,gap=u[['v_bounce','v_pullback','v_range','v_ret','v_gap']].to_numpy(float).T
    loc=(l-h)/np.maximum(w,1.5e-5)
    p=y.mean(0);v=np.maximum(.0001,p*(1-p))
    bias=(np.average(y,weights=deg,axis=0)-p)**2/v
    ld=np.average(loc,weights=deg)-loc.mean()
    degree=(bias[0]-bias[1:].mean())*np.sign(ld)
    out=dict(degree=degree,ld=ld,coverage=np.corrcoef(sz,cov)[0,1])
    masks={}
    for pct in levels:
        k=pct/100
        code=(sz>=1-k).astype(int)+2*(cov>=1-k)
        labels=G+['L','C']
        for name,ix in zip(labels,[code==a for a in range(4)]+[sz>=1-k,cov>=1-k]):
            key=str(pct)+name
            assert ix.sum()>10
            masks[key]=u.sample_id.values[ix]
            b=y[ix].mean(0)
            out[key+'_n']=ix.sum()
            for j in range(5):out[key+str(j)]=b[j]
            out[key+'_loc']=loc[ix].mean()
            out[key+'_weak']=((y[:,0]==0)&(t>=.5))[ix].mean()
            out[key+'_open']=(gap[ix]>1.5e-5).mean()
            out[key+'_sell']=((y[:,0]==0)&(y[:,1]==1))[ix].mean()
            out[key+'_fall']=((y[:,0]==0)&(y[:,1]==0))[ix].mean()
            out[key+'_ret']=rank(ret)[ix].mean()
    return out,masks
def raw_signals(f,pct=25):
    def col(g,k):return np.asarray(f[str(pct)+g+str(k)])
    terms={}
    for key,i,j in [('large','S','O'),('analyst','A','O'),('both','B','O'),('sva','S','A'),('cap','L','O'),('cov','C','O')]:
        b=np.array([col(i,k)-col(j,k) for k in range(5)])
        delta=b[0]-b[1];shock=b[0]-b[1:].mean(axis=0)
        loc=col(i,'_loc')-col(j,'_loc')
        features={'gap':b[0],'yesterday':b[1],'lag2':b[2],'jump':delta,'new':shock,
            'turn':b[1]-b[2],'cross':b[0]-col(i,'_open')+col(j,'_open'),
            'loc':loc,'wave':(b[0]**2-(b[1:]**2).mean(axis=0))*np.sign(loc),
            'pressure':col(i,'_weak')-col(j,'_weak'),'sell':col(i,'_sell')-col(j,'_sell'),
            'persist':col(i,'_fall')-col(j,'_fall'),'ret':col(i,'_ret')-col(j,'_ret'),
            'confirm':np.sign(loc)*abs(shock),'follow':b[1]*(col(j,0)-col(j,1)),
            'fade':b[1]*np.sign(abs(b[1])-abs(b[0]))}
        for n,v in features.items():terms[key+'_'+n]=v
    return terms
def build(split):
    assert split in ['Train','Validation']
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rows=[];truth=[]
    y=pd.read_parquet(split+'.parquet',columns=['sample_id','label']).set_index('sample_id').label
    assert y.index.is_unique
    for d,g in snapshots(split).groupby('date_enc'):
        assert 0<=d<=274
        feats,masks=snapshot(g,rel,[20,25,30])
        rows.append(dict(day=d,**feats))
        truth.append(dict(day=d,market=y.loc[g.sample_id].mean(),**{key:y.loc[ids].mean() for key,ids in masks.items()}))
    a=pd.DataFrame(rows).set_index('day')
    ref=pd.read_csv('Results/V230/factors.csv',index_col=0)
    np.testing.assert_allclose(a.degree,ref.loc[a.index,'simple'],atol=1.e-12,rtol=0)
    a.to_csv(D/(split+'.csv'),float_format='%.17g')
    pd.DataFrame(truth).set_index('day').to_csv(D/(split+'_outcomes.csv'))
    print(split,a[['25O_n','25S_n','25A_n','25B_n','coverage']].mean(),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        build('Train')
