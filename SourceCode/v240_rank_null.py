"""Post hoc fixed-weight rank diagnostic. Recompute V240 exactly, permute evaluation only."""
from acceleration_v239 import random_graph,remove,forward,load,SRC,Path,pd,np,threadpool_limits,sys,pq,flips
D=Path('Results/V240')
def run(split):
    assert split in ['Train','Validation']
    splits=['Train'] if split=='Train' else ['Train','Validation']
    first=100
    a=pd.concat([load(k) for k in splits],ignore_index=True)
    a=a[a.day!=250];perms={}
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
            if d>=first:
                rr,_=remove(X,center(excess))
                np.testing.assert_allclose(rr[:,0],R[:,1],atol=1e-9)
                perms[side,d]=rr
    records=[]
    for side,g in db.items():
        for start in range(100,251,25):
            tr=[d for d in g if d<start-5]
            n=sum(len(g[d][1]) for d in tr)
            xx=sum(g[d][2] for d in tr)/n;xy=sum(g[d][3] for d in tr)/n
            Z=xx+np.diag(np.r_[0.,np.full(len(xy)-1,.001)])
            cols=np.arange(len(xy)-3).tolist()
            ii=cols+[-2]
            coef=np.linalg.solve(Z[np.ix_(ii,ii)],xy[ii])
            prior=np.linalg.solve(Z[np.ix_(cols,cols)],xy[cols])
            for d in range(start,start+25):
                if d not in g:continue
                w,y,_,_=g[d]
                if y.min()==y.max():continue
                from scipy.stats import rankdata
                sp='Train' if d<250 else 'Validation'
                scores=(w[:,cols]@coef[:-1])[:,None]+perms[side,d]*coef[-1]
                scores[:,0]=w[:,ii]@coef
                vals=np.column_stack((w[:,cols]@prior,scores))
                ranks=rankdata(vals,axis=0)
                pos=y.sum();neg=len(y)-pos
                auc=(ranks[y>0].sum(0)-pos*(pos+1)/2)/(pos*neg)
                records.append([sp,side,d,start,auc[0],*auc[1:]])
    t=pd.DataFrame(records,columns=['split','side','day','start','base',*range(100)])
    p=pd.concat([pd.read_csv(D/(k+'_pred.csv')) for k in splits])
    def check(k,key):
        z=t.merge(p[p.model==k],on=['side','day'],validate='1:1')
        assert len(z)==len(t)
        np.testing.assert_allclose(z[key],z.auc,atol=1.e-10)
    check('base','base');check('extra',0)
    t.to_csv(D/'rank_null_days.csv',index=False)
    results=[]
    for (sp,side),s in t.groupby(['split','side']):
        dif=s[list(range(100))].sub(s.base,axis=0)
        m=dif.mean().values
        results.append(dict(split=sp,side=side,days=len(s),actual=m[0],placebo=m[1:].mean(),p=(1+(m[1:]>=m[0]).sum())/100,q95=np.quantile(m[1:],.95),wins_over_mean=(dif[0]-dif.iloc[:,1:].mean(axis=1)).groupby(s.start).mean().gt(0).sum()))
    q=pd.DataFrame(results)
    q.to_csv(D/'rank_null_summary.csv',index=False)
    print(q.round(8).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run('Validation')
