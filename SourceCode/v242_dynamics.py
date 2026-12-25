"""State-dependent lead for fixed group membership and market direction."""
from rolling_v237 import read,SRC,pd,Path,np,roc_auc_score,sys,threadpool_limits
from transitions_v236 import GROUP
D=Path('Results/V242');E=Path('Results/V243')
def inputs(k):
    x,t=read(k,False)
    a=pd.read_parquet(SRC/(k+'_nodes.parquet'),columns=['day','sample_id','group','id'])
    y=pd.read_parquet(k+'.parquet',columns=['date_enc','sample_id','label','Stk_enc']).set_index('sample_id').loc[a.sample_id]
    assert (a.day.values==y.date_enc.values).all() and (a.id.values==y.Stk_enc.values).all()
    a['y']=y.label.values
    g=a.groupby(['day','group']).y.mean().unstack()
    assert g.index.equals(t.index) and g.notna().all().all()
    t[list(GROUP)]=g.values-g.values.mean(1,keepdims=True)
    return {k:v if k=='M' else v[:,0] for k,v in x.items()},t
def setup(split):
    f,t=inputs('Train')
    if split=='Validation':
        v,a=inputs(split);f={k:np.vstack([m,v[k]]) for k,m in f.items()};t=pd.concat([t,a])
    assert np.array_equal(t.index,np.arange(len(t)))
    t['state']=np.select([f['M'][:,0]<=1/3,f['M'][:,0]>=2/3],['weak','strong'],default='mixed')
    return f,t
def norm(x,n):
    return ((x-x[:n].mean(0))/np.maximum(x[:n].std(0),1e-10)).clip(-3,3)/np.sqrt(x.shape[1])
def inter(x,s):
    return np.column_stack([x*s[:,i,None] for i in range(2)])
def fit(blocks,y,n):
    a=np.column_stack(blocks)
    a=a-a[:n].mean(0);z=a[:n]
    avg=y[:n].mean(0)
    b=np.linalg.solve(z.T@z+.1*n*np.eye(z.shape[1]),z.T@(y[:n]-avg))
    return avg+a[n+5:]@b,b
def fake_states(s,n,start):
    rng=np.random.default_rng(242000+start)
    for i in range(99):
        p=s.copy()
        for sl in [slice(0,n),slice(start,start+25)]:
            p[sl]=np.roll(s[sl],int(rng.integers(1,len(s[sl]))),axis=0)
        yield p
def window(f,t,start,sim=True):
    n=start-5;stop=start+25
    f={k:v[:stop] for k,v in f.items()};t=t.iloc[:stop]
    s=np.column_stack([t.state==q for q in ['weak','strong']]).astype(float)
    states=norm(s,n)
    ns=[s]+(list(fake_states(s,n,start)) if sim else [])
    width=f['M'][:,5:].reshape(-1,4,5)+f['M'][:,None,:5]
    Y=t[list(GROUP)].values
    z=t.iloc[start:].copy();z['start']=start;z['fit_last']=n-1
    rows=[];effects=[];losses=[]
    for i,name in enumerate(GROUP):
        own=norm(width[:,i],n);rel=norm(width[:,i]-width.mean(1),n)
        b=[own,norm(f['M'][:,:5],n),states,rel,inter(rel,s)]
        others=[j for j in range(4) if i!=j]
        leaders=width[:,others,:2]
        raw=leaders-leaders.mean(1,keepdims=True)
        x=norm(raw.reshape(stop,-1),n)
        y=Y[:,i];truth=y[start:]
        baseline=fit(b,y,n)[0];stat=fit(b+[x],y,n)[0]
        dynamic=[fit(b+[x,inter(x,j)],y,n)[0] for j in ns]
        dyn=dynamic[0]
        losses.append((truth-stat)**2-(np.array(dynamic)-truth)**2)
        frame=z[['state','start','fit_last']].copy();frame['group']=name
        frame['truth']=truth;frame['own']=baseline;frame['static']=stat;frame['dynamic']=dyn
        frame['gain']=(truth-stat)**2-(truth-dyn)**2
        rows.append(frame)
        # Omit one source contrast in interactions, retaining the two others' difference.
        for k,src in enumerate(others):
            a,c=[j for j in range(3) if j!=k]
            # Retain only the orthonormal contrast of the remaining two sources.
            # In standardized coordinates multiply by prefix SD to recover raw units before clipping.
            scale=np.maximum(raw[:n].std(0),1e-10)
            reduced=(x[:,2*a:2*a+2]*scale[a]-x[:,2*c:2*c+2]*scale[c])/np.sqrt(scale[a]**2+scale[c]**2)
            reduced_fit=fit(b+[x,inter(reduced,s)],y,n)[0]
            h=frame[['state','start']].copy();h['source']=GROUP[src];h['dest']=name
            h['gain']=(truth-reduced_fit)**2-(truth-dyn)**2
            h['effect']=dyn-reduced_fit
            h['spread']=raw[start:,k,0]
            effects.append(h)
    g=pd.concat(rows);e=pd.concat(effects)
    mods={k:norm(v,n) for k,v in f.items()}
    fixed=list(mods.values())+[states]+[inter(mods[k],s) for k in 'MTCP']
    joint=t[['target',*list(GROUP)]].values
    before=fit(fixed,joint,n)[0]
    after=np.array([fit(fixed+[inter(mods['D'],p)],joint,n)[0] for p in ns])
    before[:,0]=before[:,0].clip(0,1);after[:,:,0]=after[:,:,0].clip(0,1)
    z['static']=before[:,0];z['dynamic']=after[0,:,0]
    z['other_gain']=(((joint[start:,1:]-before[:,1:])**2-(joint[start:,1:]-after[0,:,1:])**2)).mean(1)
    net=(joint[start:,0]-before[:,0])**2-(joint[start:,0]-after[:,:,0])**2
    z['gain']=net[0]
    return g,e,z,np.mean(losses,0),net
def run(split):
    f,t=setup(split)
    runs=[window(f,t,d) for d in ([250] if split=='Validation' else range(100,250,25))]
    g,e,z=[pd.concat([r[i] for r in runs]) for i in range(3)]
    g.index.name=e.index.name=z.index.name='day'
    a=g.groupby(level=0).gain.mean()
    for i,root,ref in [(3,D,a),(4,E,z.gain)]:
        m=np.concatenate([r[i] for r in runs],axis=1)
        np.testing.assert_allclose(m[0],ref.values,atol=1.e-12)
        pd.DataFrame(m.T,index=ref.index).to_csv(root/(split+'_null.csv'))
        vals=m.mean(1);print(root,'placebo mean',vals[1:].mean(),'p',(1+(vals[1:]>=vals[0]).sum())/100)
    g.to_csv(D/(split+'_pred.csv'));z.to_csv(E/(split+'_pred.csv'));e.to_csv(D/(split+'_edges.csv'))
    er=[]
    for (state,src,dest),v in e.groupby(['state','source','dest']):
        gains=v.groupby('start').gain.mean()
        er.append(dict(state=state,source=src,dest=dest,n=len(v),gain=v.gain.mean(),wins=(gains>0).sum(),folds=len(gains),min_drop=(v.gain.sum()-v.gain.max())/(len(v)-1),alignment=v.spread.corr(v.effect)))
    pd.DataFrame(er).to_csv(D/(split+'_pairs.csv'),index=False)
    for root,u,key,models in [(D,g,'truth',['own','static','dynamic']),(E,z,'target',['static','dynamic'])]:
        rows=[]
        for state,w in [('all',u),*u.groupby('state')]:
            item=dict(state=state,days=w.index.nunique(),gain=w.gain.mean())
            for model in models:item[model]=((w[model]-w[key])**2).mean()
            if root==E:
                item['group_gain']=w.other_gain.mean()
                for model in models:
                    m=w[w.breadth>.2];event=m.target<=.2
                    item['starts']=event.sum()
                    item['onset_'+model]=roc_auc_score(event,-m[model]) if event.nunique()==2 else np.nan
                    for k,mask in [('down',w.target<=.2),('up',w.target>=.8)]:
                        item[k]=mask.sum();item[k+'_'+model]=((w[model][mask]-w.target[mask])**2).mean()
            rows.append(item)
        tab=pd.DataFrame(rows);tab.to_csv(root/(split+'_summary.csv'),index=False)
        print(tab.round(8).to_string(index=False))
if __name__=='__main__':
    split=sys.argv[1];assert split in ['Train','Validation']
    with threadpool_limits(1):run(split)

