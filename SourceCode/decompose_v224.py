"""Exploratory regime shift diagnostics after V223, Train and Validation only."""
from states_v222 import read,panel,auc,extreme,matrix,TRAIN,Path,pd,np,threadpool_limits,expit,roc_auc_score
from scipy.stats import rankdata
from scipy.optimize import minimize
from price_v14 import spacing
D=Path('Results/V224')
def day(g):
    c,t,u=g[['feature013','feature011','up_lag0']].to_numpy().T
    n=len(c)
    live=(c!=0)&(t!=0)
    zero=max(c[live&(u==0)])
    dx,align=spacing(c[live]-zero)
    assert align>.95
    ticks=np.rint((c-zero)/dx)
    tail=(abs(abs(ticks)-10000)<=100)&live
    _,i,cnt=np.unique(c,return_inverse=True,return_counts=True)
    rep=cnt[i]-1
    loss=rep/(rep+1)
    r=(rankdata(c)-.5)/n-.5
    v=(rankdata(t)-.5)/n-.5
    s=np.sign(v);s-=s.mean()
    b=(20*(2*rankdata(c)-1)//(2*n)).astype(int)
    partial=np.corrcoef(r*r,v-(v@r)/(r@r)*r)[0,1]
    spread=np.diff(np.percentile(ticks[live],[25,75]))[0]
    imb=np.sign(ticks[tail]).sum()/n
    a=dict(tail=tail.sum(),pair=(tail@rep)/2,loss=loss[tail].sum(),pos=(tail&(ticks>0)).sum(),
           neg=(tail&(ticks<0)).sum(),imb=imb,skew=imb-tail.mean()*np.sign(ticks[live]).mean(),
           partial=-partial,spread=spread,align=align)
    for k,l in [('full',loss),('no_tail',loss*(~tail)),('only_tail',loss*tail)]:
        w=1-l
        e=w-(np.bincount(b,weights=w)/np.maximum(1,np.bincount(b)))[b]
        a[k+'H']=w.mean()+s@w/n;a[k+'A']=s@e/n;a[k+'C']=v@e/n
    return a
def run():
    z,a,f=data=read(True)
    cols=['feature013','feature011','up_lag0','date_enc']
    g=pd.concat([pd.read_parquet(s+'.parquet',columns=cols) for s in ['Train','Validation']])
    q=pd.DataFrame([dict(day=d,**day(b)) for d,b in g.groupby('date_enc')]).set_index('day')
    np.testing.assert_allclose(q[['fullH','fullA','fullC']],z[['H','A','C']],rtol=0,atol=1.e-12)
    q.to_csv(D/'daily.csv')
    for sel in [slice(0,250),slice(250,275)]:
        t=q.iloc[sel]
        print(t[['tail','pair','loss','pos','neg']].sum().to_dict(),t.spread.median(),flush=True)
    def pct(v):
        v=np.asarray(v)
        return np.sign(v[:,None]-v[:49]).sum(1)/50
    x=z.X.values
    w=1/np.sqrt(z.n.values-1)
    r=abs(z.wing.values)
    gate=(1+pct(r))/2
    frames=[];windows=[];evt=[];sensitivity=[]
    for tag in TRAIN+['validation','offset_225']:
        days,j,y,l,p,den,starts,rate,m=panel(data,tag)
        prefix=99 if tag=='frozen' else days.min()-1
        assert prefix<=249
        B=m['V216'];W=m['wing']
        sc={'V216':B,'V223':W}
        for k in ['no_tail','only_tail']:
            sc[k]=B+w*sum(pct(q[k+c])-pct(z[c]) for c in 'HAC')/4
        for k in ['imb','skew']:
            sc[k+'_plus']=B+w*pct(q[k])/2
            sc[k+'_minus']=B-w*pct(q[k])/2
        adj=(q.partial.values-x)
        sc['partial']=B+adj-np.median(adj[:49])
        # Estimate the state-dependent level of X on a past prefix. No next-day labels.
        for name,features in [('wing2',[r*r]),('spread',[np.log(q.spread)]),
                         ('joint',[r*r,(z.breadth-.5)**2,np.log(q.spread)])]:
            A=np.column_stack(features)
            A=(A-A[:prefix].mean(0))/A[:prefix].std(0)
            a0=A[:prefix]
            shift=A@np.linalg.solve(a0.T@a0+np.eye(A.shape[1])*prefix/10,a0.T@x[:prefix])
            if name in ['wing2','spread']:
                cap=np.clip(shift,shift[:prefix].min(),shift[:prefix].max())
                sc[name+'_bounded']=W-(1-gate/2)*cap
                sc[name+'_level']=W-np.median(shift[:prefix])*(1-gate/2)
            sc[name]=B-shift
            sc[name+'_gate']=W-(1-gate/2)*shift
        if tag in TRAIN[:3]+['validation']:
            frames.append(pd.DataFrame(dict(day=days[j],y=y,**{k:v[days][j]+l for k,v in sc.items()})))
        for k,v in sc.items():
            s=v[days]
            T=matrix(s[j]+l,y,starts,p)
            windows.append(dict(name=k,tag=tag,auc=auc(T,den)))
            if tag=='validation':
                if k=='V216':base=T
                for d in [*days,'top2','none']:
                    keep=~np.isin(days,[265,268] if d=='top2' else ([] if d=='none' else [d]))
                    mask=np.outer(keep,keep)
                    sensitivity.append(dict(name=k,excluded=d,n=keep.sum(),auc=auc(T,den,mask),delta=auc(T,den,mask)-auc(base,den,mask)))
            if tag in ['validation','early']:
                sel=(days<250) if tag=='early' else np.ones(len(days),bool)
                pick=np.outer((rate>=.8)&sel,(rate<=.2)&sel)
                keep=(pick|pick.T)&(abs(days[:,None]-days)>=(12 if tag=='early' else 0))
                evt.append(dict(name=k,tag=tag,day=extreme(s[sel],rate[sel]),weighted=auc(T,den,keep)))
    tab=pd.DataFrame(windows).pivot(index='name',columns='tag',values='auc')
    tab['main']=tab[TRAIN[:3]].mean(1);tab['off']=tab[TRAIN[3:6]].mean(1)
    ref=pd.read_csv('Results/V223/windows.csv',index_col=0)
    np.testing.assert_allclose(tab.loc[['V216','V223']],ref.loc[['V216','wing'],tab.columns],atol=1e-11,rtol=0)
    tab.to_csv(D/'windows.csv')
    pd.DataFrame(sensitivity).to_csv(D/'sensitivity.csv',index=False)
    pd.DataFrame(evt).to_csv(D/'events.csv',index=False)
    past=pd.concat(frames)
    tr=past[past.day<=248];val=past[past.day>=250].copy()
    assert len(tr)==474005
    out=[]
    for k in sc:
        A=np.column_stack([np.ones(len(tr)),tr[k]])
        def fun(coef):
            h=A@coef
            return np.mean(np.logaddexp(0,h)-tr.y.values*h),A.T@(expit(h)-tr.y.values)/len(h)
        fit=minimize(fun,[0.,1.],jac=True,method='BFGS',tol=1e-10)
        a,b=fit.x
        assert np.linalg.norm(fit.jac)<1e-7
        val['pred']=expit(a+b*val[k])
        d=val.groupby('day')[['pred',k,'y']].mean()
        med=tr.groupby('day')[k].mean().median()
        up=d.y>=.8;dn=d.y<=.2
        pred=d.pred>=.5
        out.append(dict(name=k,slope=b,avg=d.pred.mean(),actual=d.y.mean(),brier=((val.y-val.pred)**2).mean(),
            hit_up=(pred&up).sum(),hit_down=(~pred&dn).sum(),median_up=((d[k]>=med)&up).sum(),median_down=((d[k]<med)&dn).sum()))
    res=pd.DataFrame(out).set_index('name').join(tab[['main','off','frozen','validation']]).join(pd.DataFrame(evt).pivot(index='name',columns='tag',values='weighted').add_prefix('ext_'))
    res.to_csv(D/'diagnostics.csv')
    print(res[res.index.str.endswith(("bounded","level"))].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
