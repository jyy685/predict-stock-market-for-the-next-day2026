"""Exploratory difference in turn rates on the exact same targets."""
from follow_v238 import load,SRC,Path,pd,np,threadpool_limits,sys,roc_auc_score,flips
from transitions_v236 import relation,pq
from rolling_v237 import SETS
from scipy.sparse import csr_matrix
D=Path('Results/V239')
def random_graph(h,rel,d):
    u,v=next(relation(rel,d,pd.Index(h.id)))
    a=h.group.values;src=np.r_[u,v];tgt=np.r_[v,u]
    keep=(a[src]>0)&(a[tgt]==0)
    W=csr_matrix((np.ones(keep.sum()),(tgt[keep],src[keep])),shape=(len(h),len(h)))
    s=np.flatnonzero(a>0);lag=h.path.values//2%2
    key=(a[s]*(h.sector.max()+1)+h.sector.values[s])*2+lag[s]
    rng=np.random.default_rng(239000+d)
    ix=np.argsort(key+rng.random((99,len(key))),axis=1)[:,np.argsort(np.argsort(key))]
    assert (key[ix]==key).all()
    vals=np.zeros((len(h),100),np.int8)
    vals[s,0]=h.path.values[s]%2
    vals[s,1:]=vals[s,0][ix].T
    return W,lag,(vals!=lag[:,None]).astype(float)
def remove(x,z):
    coef,_,r,_=np.linalg.lstsq(x,z,rcond=1.e-9)
    return z-x@coef,r
def data(a,hist,start):
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    stats=[];db={'up':{},'down':{}};null=[]
    for day,dayframe in a.groupby('day'):
        if day>=start:
            h=hist.get_group(day)
            W,lag,sw=random_graph(h,rel,day)
        for side,g in dayframe.groupby('direction'):
            y=g.target.values
            ctrl=np.column_stack([np.eye(16)[g.path.values//2],g[['size','degree','turn','ret']],np.log(g[['risk0','risk1']].values)])
            z=np.column_stack([ctrl,g.flip0/g.risk0,g.flip1/g.risk1])
            _,j,c=np.unique(g.sector.values,return_inverse=True,return_counts=True)
            def center(m):
                avg=np.zeros((len(c),m.shape[1]))
                np.add.at(avg,j,m)
                return m-avg[j]/c[j,None]
            zc=center(z);x=zc[:,:-2]
            R,r=remove(x,zc[:,-2:])
            delta=R[:,0]-R[:,1]
            mat=np.column_stack([np.ones(len(g)),ctrl,R,delta])
            db[side][day]=(mat,y,mat.T@mat,mat.T@y)
            if day<start or len(g)-len(c)-r<10:continue
            e,_=remove(x,center(y[:,None]))
            e=e.ravel()
            def cor(v):
                den=np.linalg.norm(e)*np.linalg.norm(v)
                return e@v/den if den>1.e-9 else np.nan
            ii=pd.Index(h.id).get_indexer(g.id)
            assert min(ii)>=0
            adj=W[ii].multiply((lag==int(side=='down'))[None,:]).tocsr()
            counts=adj@sw
            np.testing.assert_array_equal(counts[:,0],g.flip0)
            np.testing.assert_array_equal(adj.sum(1).A1,g.risk0)
            ex=counts/g.risk0.values[:,None]
            Q=np.column_stack([x,zc[:,-1]])
            ey,_=remove(Q,center(y[:,None]))
            er,_=remove(Q,zc[:,-2])
            den=np.linalg.norm(ey)*np.linalg.norm(er)
            if den<1.e-9:continue
            sim=ey.ravel()@ex/den
            assert np.isclose(sim[0],ey.ravel()@er/den,atol=1e-7)
            stats.append(dict(day=day,side=side,n=len(g),df=len(g)-len(c)-r,today=cor(R[:,0]),lag=cor(R[:,1]),diff=cor(delta),conditional=sim[0],changing=(np.ptp(counts,axis=1)>0).mean()))
            null.append([day,side,*sim])
    return db,pd.DataFrame(stats),pd.DataFrame(null,columns=['day','side',*range(100)])
def forward(db,first):
    out=[]
    for side,g in db.items():
        for start in ([250] if first==250 else range(100,250,25)):
            tr=[d for d in g if d<start-5]
            n=sum(len(g[d][1]) for d in tr)
            xx=sum(g[d][2] for d in tr)/n;xy=sum(g[d][3] for d in tr)/n
            Z=xx+np.diag(np.r_[0.,np.full(len(xy)-1,.001)])
            cols=np.arange(len(xy)-3).tolist()
            for key,extra in dict(base=[],today=[-3],lag=[-2],diff=[-1],both=[-3,-2]).items():
                ii=cols+extra
                coef=np.linalg.solve(Z[np.ix_(ii,ii)],xy[ii])
                for d in range(start,start+25):
                    if d not in g:continue
                    w,y,_,_=g[d];s=w[:,ii]@coef
                    auc=roc_auc_score(y,s) if 0<y.sum()<len(y) else np.nan
                    out.append(dict(day=d,start=start,side=side,fit_last=max(tr),n=len(y),model=key,loss=((s.clip(0,1)-y)**2).mean(),auc=auc,coef=coef[len(cols)] if extra else np.nan))
    return pd.DataFrame(out)
def alarms(split):
    def table(k):return pd.read_csv(Path('Results/V237')/(k+'_pred.csv'),index_col=0)
    y=table(split);a=table('Train')
    out=[]
    for start,g in y[y.start>=150].groupby('start'):
        past=a[(a.index<start-5)&(a.breadth>.2)]
        v=g[g.breadth>.2];event=v.target<=.2
        for k in SETS:
            t=past[k].quantile(.2);flag=v[k]<=t
            out.append(dict(start=start,model=k,threshold=t,n=len(v),events=event.sum(),alerts=flag.sum(),hits=(flag&event).sum(),false=(flag&~event).sum()))
    frame=pd.DataFrame(out);frame.to_csv(D/(split+'_alarms.csv'),index=False)
    print(frame.groupby('model')[['n','events','alerts','hits','false']].sum().to_string())
def run(split):
    assert split in ['Train','Validation']
    a=load('Train');first=100
    if split=='Validation':
        a=pd.concat([a,load(split)],ignore_index=True);first=250
    h=pd.read_parquet(SRC/(split+'_nodes.parquet')).groupby('day')
    db,r,p=data(a[(a.risk0>=5)&(a.risk1>=5)],h,first)
    b=forward(db,first)
    for k,z in [('partial',r),('null',p),('pred',b)]:z.to_csv(D/(split+'_'+k+'.csv'),index=False)
    rows=[];effects=[]
    for side,t in r.groupby('side'):
        sims=p[p.side==side].iloc[:,2:].mean().values
        tmp=t[['today','lag','diff','conditional','changing']].mean().to_dict()
        tmp.update(side=side,days=len(t),conditional_null=sims[1:].mean(),p_cond=(1+(sims[1:]>=sims[0]).sum())/100)
        if first==100:
            tmp['p_diff']=flips(t.groupby((t.day-100)//10)['diff'].sum().reindex(range(15),fill_value=0).values,1)
        effects.append(tmp)
        sub=b[b.side==side];counts=sub[sub.model=='base'].n.sum()
        for metric in ['loss','auc']:
            wide=sub.pivot(index='day',columns='model',values=metric)
            for prev,k in [('base','today'),('base','lag'),('base','diff'),('base','both'),('lag','both')]:
                gain=(wide[prev]-wide[k])*(1 if metric=='loss' else -1)
                fold=gain.groupby((wide.index-first)//25).mean()
                rows.append(dict(side=side,metric=metric,prev=prev,model=k,n=counts,days=gain.count(),base=wide[prev].mean(),gain=gain.mean(),wins=(fold>0).sum(),worst=fold.min(),min_drop_day=(gain.sum()-gain.max())/(gain.count()-1)))
    for key,items in [('summary',effects),('contrasts',rows)]:
        df=pd.DataFrame(items);df.to_csv(D/(split+'_'+key+'.csv'),index=False)
        print(df.round(8).to_string(index=False))
    alarms(split)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1])
