"""Use the graph and groups known at the time the neighbor switched."""
from acceleration_v239 import random_graph,remove,forward,load,SRC,Path,pd,np,threadpool_limits,sys,pq,flips
D=Path('Results/V240')
def run(split):
    assert split in ['Train','Validation']
    splits=['Train'] if split=='Train' else ['Train','Validation']
    first=100 if split=='Train' else 250
    a=pd.concat([load(k) for k in splits],ignore_index=True)
    hist=pd.concat([pd.read_parquet(SRC/(k+'_nodes.parquet')) for k in splits],ignore_index=True).groupby('day')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    db={'up':{},'down':{}};stats=[];null=[]
    for d,t in a[(a.risk0>=5)&(a.risk1>=5)&(a.day>0)].groupby('day'):
        h=hist.get_group(d-1)
        W,lag,sw=random_graph(h,rel,d-1)
        pred=pd.Series(sw[:,0]).groupby([h.group.values,h.sector.values,lag]).transform('mean').values
        q=h.group.values
        for side,g in t.groupby('direction'):
            ii=pd.Index(h.id).get_indexer(g.id)
            keep=(ii>=0)&(q[ii]==0)
            ii=ii[keep];g=g.iloc[keep]
            assert (g.path.values//2==h.path.values[ii]%16).all()
            A=W[ii].multiply((lag==int(side=='down'))[None,:]).tocsr()
            risk=A.sum(1).A1;take=risk>=5
            if not take.any():continue
            g=g.iloc[take];ii=ii[take];risk=risk[take]
            A=A[take].multiply((1/risk)[:,None]).tocsr()
            rate=A@sw;expect=A@pred
            excess=rate-expect[:,None]
            parts=A@((sw[:,0]-pred)[:,None]*(q[:,None]==np.arange(1,4)))
            np.testing.assert_allclose(parts.sum(1),excess[:,0],atol=1e-10)
            y=g.target.values
            ctrl=np.column_stack([np.eye(16)[g.path.values//2],g[['size','degree','turn','ret']],h[['turn','ret']].values[ii],np.log(g[['risk0','risk1']].values),np.log(risk)])
            _,j,c=np.unique(g.sector.values,return_inverse=True,return_counts=True)
            def center(m):
                avg=np.zeros((len(c),m.shape[1]))
                np.add.at(avg,j,m)
                return m-avg[j]/c[j,None]
            X=center(ctrl)
            R,r=remove(X,center(np.column_stack([expect,excess[:,0]])))
            mat=np.column_stack([np.ones(len(g)),ctrl,R,R.sum(1)])
            db[side][d]=(mat,y,mat.T@mat,mat.T@y)
            if d<first or len(g)-len(c)-r<10:continue
            e,_=remove(X,center(y[:,None]))
            e=e.ravel()
            scale=np.linalg.norm(e)*np.linalg.norm(R[:,1])
            if scale<1.e-9:continue
            sim=e@excess/scale
            contrib=e@parts/scale
            assert np.isclose(sim[0],sum(contrib))
            def corr(v):
                norm=np.linalg.norm(e)*np.linalg.norm(v)
                return e@v/norm if norm>1e-9 else np.nan
            stats.append(dict(day=d,side=side,n=len(g),raw=corr(R.sum(1)),expected=corr(R[:,0]),extra=sim[0],S=contrib[0],A=contrib[1],B=contrib[2],changed=(np.ptp(rate,axis=1)>0).mean()))
            null.append([d,side,*sim])
    b=forward(db,first)
    b.model=b.model.replace({'today':'expected','lag':'extra','diff':'raw'})
    r=pd.DataFrame(stats);p=pd.DataFrame(null,columns=['day','side',*range(100)])
    for k,z in [('partial',r),('null',p),('pred',b)]:z.to_csv(D/(split+'_'+k+'.csv'),index=False)
    rows=[];effects=[]
    for side,t in r.groupby('side'):
        sims=p[p.side==side].iloc[:,2:].mean().values
        tmp=t[['raw','expected','extra','S','A','B','changed']].mean().to_dict()
        tmp.update(side=side,days=len(t),null_avg=sims[1:].mean(),p_neg=(1+(sims[1:]<=sims[0]).sum())/100)
        if first==100:
            tmp['p_block_neg']=flips(-t.groupby((t.day-100)//10).extra.sum().reindex(range(15),fill_value=0).values,1)
        effects.append(tmp)
        sub=b[b.side==side];counts=sub[sub.model=='base'].n.sum()
        for prev,k in [('base','expected'),('base','extra'),('base','raw'),('base','both'),('expected','both')]:
            m=sub[sub.model==k].set_index('day')
            base=sub[sub.model==prev].set_index('day')
            gain=base.loss-m.loss
            fold=gain.groupby(m.start).mean()
            rows.append(dict(side=side,prev=prev,model=k,n=counts,days=len(gain),base=base.loss.mean(),gain=gain.mean(),wins=(fold>0).sum(),worst=fold.min(),min_drop_day=(gain.sum()-gain.max())/(len(gain)-1),auc_gain=(m.auc-base.auc).mean()))
    for key,items in [('summary',effects),('contrasts',rows)]:
        df=pd.DataFrame(items);df.to_csv(D/(split+'_'+key+'.csv'),index=False)
        print(df.round(8).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1])
