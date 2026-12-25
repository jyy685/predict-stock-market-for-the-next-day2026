"""Conditional shock interactions, blocked evaluation and refitted placebos."""
from acceleration_v239 import load,SRC,Path,pd,np,threadpool_limits,sys,pq,random_graph,remove
from scipy.stats import rankdata
D=Path('Results/V241')
def make(split):
    keys=['Train'] if split=='Train' else ['Train','Validation']
    a=pd.concat([load(k) for k in keys],ignore_index=True)
    hists=pd.concat([pd.read_parquet(SRC/(k+'_nodes.parquet')) for k in keys],ignore_index=True).groupby('day')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    db={'up':{},'down':{}}
    a=a[(a.risk0>=5)&(a.risk1>=5)&(~a.day.isin([0,250]))]
    for d,t in a.groupby('day'):
        if split=='Validation' and 245<=d<250:continue
        h=hists.get_group(d-1)
        W,lag,sw=random_graph(h,rel,d-1)
        q=h.group.values
        pred=pd.Series(sw[:,0]).groupby([q,h.sector.values,lag]).transform('mean').values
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
            raw=A@sw-(A@pred)[:,None]
            y=g.target.values
            ctrl=np.column_stack([np.eye(16)[g.path.values//2],g[['size','degree','turn','ret']],h[['turn','ret']].values[ii],np.log(g[['risk0','risk1']].values),np.log(risk)])
            _,j,c=np.unique(g.sector.values,return_inverse=True,return_counts=True)
            def center(m):
                avg=np.zeros((len(c),m.shape[1]))
                np.add.at(avg,j,m)
                return m-avg[j]/c[j,None]
            X=center(ctrl)
            def project(m):
                return remove(X,center(m))[0]
            Z=project(raw)
            code=g.path.values%8
            stay=np.isin(code,[0,7])
            kind=np.where(stay,'stay',np.where(code%2==code//2%2,'recent','rebound'))
            strength=(g.ret.values+h.ret.values[ii]-1)*(1 if side=='down' else -1)
            F=np.stack([Z,project(Z*stay[:,None]),project(Z*strength[:,None])],axis=2)
            B=np.column_stack([np.ones(len(y)),ctrl])
            # Daily residualization makes the unpenalized and base blocks orthogonal.
            assert np.max(np.abs(B.T@F.reshape(len(y),-1)))<1.e-6
            xx=np.einsum('nri,nrj->rij',F,F)
            xy=np.einsum('nri,n->ri',F,y)
            db[side][d]=(B,y,F,kind,B.T@B,B.T@y,xx,xy,project(y[:,None]).ravel())
        if d%50==0:print('built',d,flush=True)
    return db
def auc(y,s):
    p=y.sum();n=len(y)-p
    if not min(n,p):return np.full(s.shape[1],np.nan)
    return (rankdata(s,axis=0)[y>0].sum(axis=0)-p*(p+1)/2)/(p*n)
def score(split,db):
    summary=[];out=[];perms=[];coef=[]
    v=split=='Validation'
    ref=pd.read_csv(Path('Results/V240')/(split+'_pred.csv')).query("model=='extra'").set_index(['day','side'])
    for side,days in db.items():
        for start in ([250] if v else range(100,250,25)):
            tr=[d for d in days if d<start-5]
            n=sum(len(days[d][1]) for d in tr)
            xx,xy,H,U=[sum(days[d][k] for d in tr) for k in [4,5,6,7]]
            b=np.linalg.solve(xx+.001*n*np.diag(np.r_[0.,np.ones(len(xy)-1)]),xy)
            H=H+np.eye(3)[None,:,:]*.001*n
            short=U[:,0]/H[:,0,0]
            full=np.linalg.solve(H,U[:,:,None])[:,:,0]
            coef.append(dict(side=side,start=start,last=max(tr),base=short[0],shock=full[0,0],stay=full[0,1],strength=full[0,2]))
            for d in range(start,start+25):
                if d not in days:continue
                B,y,F,kind,_,_,_,_,e=days[d]
                pred=(B@b)[:,None];old=pred+F[:,:,0]*short;new=pred+np.einsum('nri,ri->nr',F,full)
                A=auc(y,old);C=auc(y,new)
                if np.isfinite(A[0]):perms.append([d,side,*(C-A)])
                record=ref.loc[(d,side)]
                assert record.n==len(y)
                np.testing.assert_allclose(np.mean((old[:,0].clip(0,1)-y)**2),record.loss,atol=1.e-10)
                np.testing.assert_allclose(A[0],record.auc,atol=1.e-10)
                for label in ['all','stay','recent','rebound']:
                    ix=(kind==label) if label!='all' else np.ones(len(y),bool)
                    if not ix.any():continue
                    Y=y[ix];s=old[ix,0];u=new[ix,0];z=F[ix,0,0]
                    plain,aa,cc=auc(Y,np.column_stack([pred[ix,0],s,u]))
                    corr=np.corrcoef(z,e[ix])[0,1] if len(z)>4 and min(z.std(),e[ix].std())>1e-8 else np.nan
                    L=((s.clip(0,1)-Y)**2).mean();M=((u.clip(0,1)-Y)**2).mean()
                    out.append(dict(day=d,start=start,side=side,kind=label,n=len(Y),plain=plain,v240_gain=aa-plain,base=aa,new=cc,gain=cc-aa,brier0=L,brier_gain=L-M,assoc=corr))
    r=pd.DataFrame(out);p=pd.DataFrame(perms,columns=['day','side',*range(100)])
    for (side,kind),g in r.groupby(['side','kind']):
        m=g.groupby('start').gain.mean()
        row=dict(side=side,kind=kind,days=g.gain.count(),n=g.n.sum(),v240_gain=g.v240_gain.mean(),base=g.base.mean(),gain=g.gain.mean(),wins=(m>0).sum(),brier_gain=g.brier_gain.mean(),assoc=g.assoc.mean(),assoc_days=g.assoc.count())
        if kind=='all':
            sim=p[p.side==side].iloc[:,2:].mean().values
            assert np.isclose(sim[0],row['gain'])
            row.update(null=sim[1:].mean(),p_null=(1+(sim[1:]>=sim[0]).sum())/100)
        summary.append(row)
    for key,frame in [('pred',r),('coef',pd.DataFrame(coef)),('null',p),('summary',pd.DataFrame(summary))]:
        frame.to_csv(D/(split+'_'+key+'.csv'),index=False)
    print(frame.round(8).to_string(index=False))
if __name__=='__main__':
    split=sys.argv[1];assert split in ['Train','Validation']
    with threadpool_limits(1):score(split,make(split))

