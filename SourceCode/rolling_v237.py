"""Historical forecasts with fixed regularization, loss contrasts and matched nulls."""
from transitions_v236 import D as SRC,Path,pd,np,threadpool_limits,sys,H
from sklearn.metrics import roc_auc_score
D=Path('Results/V237')
CHAIN=['M','MT','MTC','MTCP','MTCPD']
SETS=CHAIN+['T','PD']
def read(split,rep=True):
    assert split in ['Train','Validation']
    with np.load(SRC/(split+'_null.npz')) as file:
        features={k:(file[k] if rep or k=='M' else file[k][:,:1]) for k in file.files}
    a=pd.read_parquet(split+'.parquet',columns=['date_enc','label','up_lag0'])
    y=a.groupby('date_enc').label.agg(['mean','size','sum']).rename(columns={'mean':'target','size':'n','sum':'pos'})
    y['breadth']=a[a.up_lag0>=0].groupby('date_enc').up_lag0.mean()
    return features,y
def problem(validation):
    f,y=read('Train',not validation)
    if validation:
        g,t=read('Validation',False)
        f={k:np.concatenate((v,g[k])) for k,v in f.items()}
        y=pd.concat((y,t))
    assert np.array_equal(y.index,np.arange(len(y)))
    return f,y
def fit(a,y,end,stop):
    assert stop-end==30 and end<=245
    tr=a[:end];va=a[stop-25:stop]
    center=tr.mean(0);avg=y[:end].mean()
    u=tr-center
    beta=np.linalg.solve(u.T@u+np.eye(tr.shape[1])*.1*end,u.T@(y[:end]-avg))
    return np.clip(avg+(va-center)@beta,0,1)
def prepare(f,end,stop,rep=0):
    a={}
    for k,v in f.items():
        x=(v[:stop] if k=='M' else v[:stop,rep])
        u=x[:end]
        z=(x-u.mean(0))/np.maximum(u.std(0),1e-10)
        a[k]=z.clip(-3,3)/np.sqrt(x.shape[1])
    return a
def model(a,key,y,end,stop):
    return fit(np.column_stack([a[k] for k in key]),y,end,stop)
def folds(f,y,validation):
    pred=[]
    for start in ([250] if validation else range(100,250,25)):
        end=start-5;stop=start+25;z=prepare(f,end,stop)
        t=y.iloc[start:stop].copy()
        t['start']=start;t['fit_last']=end-1
        t['prior']=y.target.values[:end].mean()
        for key in SETS:
            t[key]=model(z,key,y.target.values,end,stop)
        pred.append(t)
    return pd.concat(pred)
def nulls(f,y,ref):
    # For each contrast randomize the mechanism under test, keeping lower controls real.
    out=[]
    for r in range(1,H+1):
        estimates=[]
        for start in range(100,250,25):
            end=start-5;stop=start+25
            real=prepare(f,end,stop);fake=prepare(f,end,stop,r)
            pred={}
            for prev,key in zip(CHAIN,CHAIN[1:]):
                a=dict(real);a[key[-1]]=fake[key[-1]]
                s=model(a,key,y.target.values,end,stop)
                pred[key]=s
            estimates.append(pd.DataFrame(pred,index=np.arange(start,stop)))
        fit0=pd.concat(estimates)
        truth=ref.target.values
        for prev,key in zip(CHAIN,CHAIN[1:]):
            base=np.mean((ref[prev].values-truth)**2)
            out.append(dict(rep=r,key=key,gain=base-np.mean((fit0[key].values-truth)**2)))
    return pd.DataFrame(out)
def measure(y,q):
    r=y.target.values;s=y[q].values;p=y.pos.values;n=y.n.values
    wins=(np.sign(s[:,None]-s[None,:])+1)/2
    auc=p@wins@(n-p)/(p.sum()*(n-p).sum())
    # Independent AUC check with class counts as sample weights.
    alt=roc_auc_score(np.r_[np.ones(len(s)),np.zeros(len(s))],np.tile(s,2),sample_weight=np.r_[p,n-p])
    assert abs(alt-auc)<1.e-12
    sel=y.breadth.values>.2
    event=r<=.2
    def roc(z):return roc_auc_score(event[z],-s[z]) if len(np.unique(event[z]))>1 else np.nan
    return dict(mse=np.mean((r-s)**2),auc=auc,mean=s.mean(),actual=r.mean(),direction=((s>=.5)==(r>=.5)).mean(),down_auc=roc(slice(None)),onset_auc=roc(sel),
         up=((r>=.8)&(s>=.5)).sum(),down=(event&(s<.5)).sum(),onset=(event&sel&(s<.5)).sum(),false_alarms=((~event)&sel&(s<.5)).sum(),events=event.sum(),starts=(event&sel).sum())
def flips(loss,size):
    z=loss.reshape(-1,size).sum(axis=1)
    n=len(z)
    if n<=16:
        signs=2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1
        return (signs@z>=z.sum()-1.e-14).mean()
    rng=np.random.default_rng(237)
    signs=rng.choice([-1,1],(49999,n))
    return (1+(signs@z>=z.sum()-1.e-14).sum())/50000
def holm(v):
    i=np.argsort(v);s=np.zeros(len(v))
    s[i]=np.minimum(1,np.maximum.accumulate(np.asarray(v)[i]*np.arange(len(i),0,-1)))
    return s
def run(validation):
    f,y=problem(validation);tab=folds(f,y,validation)
    name='Validation' if validation else 'Train'
    tab.to_csv(D/(name+'_pred.csv'))
    a=pd.DataFrame([dict(model=k,**measure(tab,k)) for k in ['prior']+SETS]).set_index('model')
    a.to_csv(D/(name+'_metrics.csv'))
    print(name,a[['mse','auc','direction','down_auc','onset_auc','up','down','onset']].round(5).to_string(),flush=True)
    w=pd.DataFrame([dict(start=t,model=k,**measure(g,k)) for t,g in tab.groupby('start') for k in ['prior']+SETS])
    w.to_csv(D/(name+'_folds.csv'),index=False)
    if not validation:
        null=nulls(f,y,tab)
        null.to_csv(D/'placebos.csv',index=False)
    rows=[]
    for prev,k in zip(CHAIN,CHAIN[1:]):
        g=(tab.target-tab[prev])**2-(tab.target-tab[k])**2
        v=g.groupby(tab.start).mean()
        info=dict(model=k,baseline=prev,gain=g.mean(),relative=g.mean()/a.at[prev,'mse'],delta_auc=a.at[k,'auc']-a.at[prev,'auc'],wins=(v>0).sum(),min_fold=v.min(),min_leave_day=(g.sum()-g.max())/(len(g)-1))
        if not validation:
            vals=null[null.key==k].gain
            info.update(min_leave_fold=(v.sum()-v.max())/5,null_mean=vals.mean(),null_upper=(1+(vals>=g.mean()).sum())/(1+len(vals)))
            for size in [5,10,15]:info['p'+str(size)]=flips(g.values,size)
        rows.append(info)
    r=pd.DataFrame(rows)
    if not validation:
        for size in [5,10,15]:r['holm'+str(size)]=holm(r['p'+str(size)].values)
    r.to_csv(D/(name+'_contrasts.csv'),index=False)
    print(r.round(6).to_string(index=False))
if __name__=='__main__':
    assert sys.argv[1] in ['Train','Validation']
    with threadpool_limits(1):run(sys.argv[1]=='Validation')
