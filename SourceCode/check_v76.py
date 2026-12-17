"""Post-hoc V76 stability checks. Only Train input and day-zero pair list."""
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from risk_v76 import OUT,L,SEED

def run():
    p=pd.read_csv(OUT/'pairs.csv')
    x=pd.read_parquet('Train.parquet',columns=['date_enc','Stk_enc','label']+L)
    y=x.groupby('date_enc').label.agg(['sum','size','mean'])
    w=p.pressure.values
    num=[]
    den=[]
    for d,g in x.groupby('date_enc'):
        t=g.set_index('Stk_enc')[L]
        a,b=[t.reindex(p[k],fill_value=-1).to_numpy(float) for k in ['first','second']]
        ix=(a>=0).all(1)&(b>=0).all(1)
        delta=(a-b)*ix[:,None]
        num.append(w*(delta[:,0]-delta[:,1:].mean(1)))
        den.append(abs(w)*ix)
    rng=np.random.default_rng(SEED+2)
    boot,perm=[],[]
    for k in [150,200]:
        p1=y['sum'].to_numpy(float)[k:k+50]
        p0=y['size'].to_numpy(float)[k:k+50]-p1
        score=(np.stack(num).sum(1)/np.stack(den).sum(1))[k:k+50]
        mat=.5+.5*np.sign(score[:,None]-score[None,:])
        idx=(rng.integers(50,size=(2000,10,1))+np.arange(5))%50
        counts=np.zeros((2000,50))
        np.add.at(counts,(np.arange(2000)[:,None],idx.reshape(2000,50)),1)
        def calc(a,b):
            return ((a@mat)*b).sum(1)/(a.sum(1)*b.sum(1))
        boot.append(calc(counts*p1,counts*p0))
        order=np.argsort(rng.random((1999,10)),axis=1)
        ix=(order[:,:,None]*5+np.arange(5)).reshape(1999,50)
        perm.append(calc(p1[ix],p0[ix]))
    tab=pd.DataFrame(dict(auc150=boot[0],auc200=boot[1],diff=boot[1]-boot[0]))
    print(tab.quantile([.025,.975]))
    tab.to_csv(OUT/'boot.csv',index=False)
    sectors=np.unique(p.sector)
    rng=np.random.default_rng(SEED+1)
    masks={'all':np.ones(len(w))}
    for i in sectors:
        masks[f'drop{i}']=(p.sector!=i).to_numpy()
    for group in ['pairs','industries']:
        for rep in range(99):
            if group=='pairs':
                take=np.zeros(len(w),bool)
                for _,g in p.groupby('sector'):
                    subset=rng.permutation(g.index.to_numpy())[rng.integers(2)::2]
                    take[subset]=True
            else:
                take=np.isin(p.sector,rng.permutation(sectors)[::2])
            masks[f'{group}{rep}A']=take
            masks[f'{group}{rep}B']=~take
    z=np.column_stack(list(masks.values()))
    v=pd.DataFrame((np.stack(num)@z)/(np.stack(den)@z),columns=masks.keys())
    np.testing.assert_allclose(v['all'],pd.read_csv(OUT/'features.csv').pressure,rtol=0,atol=1e-12)
    out=pd.DataFrame(index=v.columns)
    for k in [100,150,200]:
        u=v.iloc[k:k+50]
        i,j=np.triu_indices(len(u),1)
        p1=y['sum'].to_numpy(float)[k:k+50]
        p0=y['size'].to_numpy(float)[k:k+50]-p1
        a=np.outer(p1,p0)
        out[str(k)]=.5+.5*np.sign(u.to_numpy().T[:,i]-u.to_numpy().T[:,j])@(a[i,j]-a[j,i])/a.sum()
    out['pattern']=(out['150']<.5)&(out['200']>.5)
    out.to_csv(OUT/'subsets.csv',index_label='subset')
    exceed=abs(perm[1]-perm[0])>=abs(out.iloc[0]['200']-out.iloc[0]['150'])
    pd.DataFrame(dict(second=perm[0],third=perm[1],exceed=exceed)).to_csv(OUT/'perm.csv',index=False)
    print('exceed',exceed.sum())
    print(out.iloc[0])
    print(out[out.index.str.startswith('drop')].describe())
    res=[]
    for group in ['pairs','industries']:
        for rep in range(99):
            a,b=f'{group}{rep}A',f'{group}{rep}B'
            res.append(dict(group=group,rep=rep,correlation=v.loc[100:,a].corr(v.loc[100:,b]),
                            members=int(masks[a].sum()),both=out.loc[a,'pattern']&out.loc[b,'pattern'],
                            rate=(float(out.loc[a,'pattern'])+float(out.loc[b,'pattern']))*.5))
    df=pd.DataFrame(res)
    print(df.groupby('group').mean())
    print(df.groupby('group').median())
    df.to_csv(OUT/'halves.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()

