"""Freeze point-in-time network two days before forecast, track first switches."""
from acceleration_v239 import SRC,Path,pd,np,threadpool_limits,sys,pq,remove,flips
from transitions_v236 import relation
from scipy.sparse import csr_matrix
D=Path('Results/V244')
def run(split):
    assert split in ['Train','Validation']
    a=pd.read_parquet(SRC/(split+'_nodes.parquet'))
    b=pd.read_parquet(split+'.parquet',columns=['date_enc','Stk_enc','label'])
    b=b.pivot(index='date_enc',columns='Stk_enc',values='label')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rows=[];coverage=[];sims=[]
    for d,h in a.groupby('day'):
        t=d+2
        if t<100 or t>b.index.max():continue
        Y=b.loc[d:t,h.id.values].values.T
        assert np.isfinite(Y[:,0]).all()
        q=h.group.values;orig=h.path.values%2;O=(q==0)
        w=orig.mean();state='weak' if w<=1/3 else ('strong' if w>=2/3 else 'mixed')
        s0=(Y[:,0]!=orig).astype(float)
        key=(q*(1+h.sector.max())+h.sector.values)*2+orig
        avg=pd.Series(s0).groupby(key).transform('mean').values
        rng=np.random.default_rng(244000+d)
        ix=np.argsort(key+rng.random((99,len(key))),axis=1)[:,np.argsort(np.argsort(key))]
        assert (key[ix]==key).all()
        Z=np.column_stack([s0,s0[ix].T])-avg[:,None]
        u,v=next(relation(rel,d,pd.Index(h.id)))
        i=np.r_[u,v];j=np.r_[v,u]
        ok=(orig[i]==orig[j])&(O[i]!=O[j])
        W=csr_matrix((np.ones(ok.sum()),(i[ok],j[ok])),shape=(len(q),len(q)))
        risk=W.sum(1).A1
        exposure=(W@Z)/np.maximum(risk[:,None],1)
        for ordinary in [True,False]:
            arrow='to_O' if ordinary else 'from_O'
            for val in [1,0]:
                side='down' if val else 'up'
                isbase=(O==ordinary)&(orig==val)&(risk>=5)
                keep=isbase&np.isfinite(Y).all(1)
                info=dict(day=t,anchor=d,state=state,side=side,arrow=arrow)
                coverage.append(dict(**info,risk=isbase.sum(),observed=keep.sum()))
                turn=(Y!=val)
                first=np.argmax(np.column_stack([turn,np.ones(len(q))]),axis=1)
                assert (np.eye(4)[first[keep]].sum(1)==1).all()
                for stage,names in [(0,['same','late1','late2','none']),(1,['haz1']),(2,['haz2'])]:
                    mask=keep&(first>=stage)
                    if mask.sum()<12:continue
                    g=h.iloc[mask];n=len(g)
                    ctrl=np.column_stack([np.eye(16)[g.path.values//2],g[['size','degree','turn','ret']],np.log(risk[mask])])
                    _,idx,c=np.unique(g.sector.values,return_counts=True,return_inverse=True)
                    def ctr(m):
                        means=np.zeros((len(c),m.shape[1]));np.add.at(means,idx,m)
                        return m-means[idx]/c[idx,None]
                    out=np.eye(4)[first[mask]] if stage==0 else (first[mask]==stage).astype(float)[:,None]
                    R,r=remove(ctr(ctrl),ctr(np.column_stack([out,exposure[mask]])))
                    df=n-r-len(c)
                    if df<10:continue
                    x=R[:,len(names):]
                    den=(x*x).mean(0)
                    if den[0]<1e-10:continue
                    if stage==0:assert np.max(np.abs(R[:,:4].sum(1)))<1e-7
                    for k,name in enumerate(names):
                        num=(R[:,k]@x)/n
                        rows.append(dict(**info,metric=name,n=n,df=df,rate=out[:,k].mean(),num=num[0],den=den[0]))
                        sims.append(np.stack([num,den]))
        if t%50==0:print('event',t,flush=True)
    flow=pd.DataFrame(coverage);r=pd.DataFrame(rows);sims=np.stack(sims)
    flow.to_csv(D/(split+'_coverage.csv'),index=False)
    r.to_csv(D/(split+'_daily.csv'),index=False)
    tab=[]
    for state,v in [('all',r),*r.groupby('state')]:
        for (arrow,side,met),g in v.groupby(['arrow','side','metric']):
            num,den=sims[g.index].sum(0)
            beta=10*num/np.maximum(den,1e-10)
            score=g.num.groupby((g.day-100)//25).sum()
            vals=10*(num[0]-g.num.values)/np.maximum(den[0]-g.den.values,1e-10)
            tab.append(dict(state=state,arrow=arrow,side=side,metric=met,days=len(g),rows=g.n.sum(),rate=g.rate.mean(),pp=beta[0],null=beta[1:].mean(),p2=(1+(abs(beta[1:])>=abs(beta[0])).sum())/100,posfold=(score>0).sum(),folds=len(score),min_drop=vals.min(),max_drop=vals.max()))
    s=pd.DataFrame(tab);s.to_csv(D/(split+'_summary.csv'),index=False)
    for _,g in s[s.metric.isin(['same','late1','late2','none'])].groupby(['state','arrow','side']):
        assert abs(g.pp.sum())<1e-6
    print(flow.groupby(['arrow','side'])[['risk','observed']].sum().to_string())
    print(s.query("state=='all'")[['arrow','side','metric','days','rows','pp','null','p2','posfold']].round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1])
