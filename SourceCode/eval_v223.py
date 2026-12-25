"""Fixed candidate, matched controls, and joint historical stress tests. No Test data."""
from states_v222 import panel,read,TRAIN,draw,matrix,auc,extreme,np,pd,threadpool_limits,Path,expit,roc_auc_score
from scipy.optimize import minimize
D=Path('Results/V223')
N=['V216','wing','wing_rev','three_quarters','half','V220','dilute','without_zero','without_round','no_repeat']
def run():
    z,a,f=read(True)
    anchor=np.median(z.X.values[:49])
    x=z.X.values-anchor
    scale=x[:49].std()
    u=abs(z.wing.values)
    g=(1+np.sign(u[:,None]-u[:49]).sum(1)/50)/2
    ref=pd.DataFrame(dict(X=z.X[:49],rho=u[:49]))
    ref.to_csv(D/'reference.csv',index=False,float_format='%.17g')
    rng=np.random.default_rng(223)
    rows=[];past=[];stress=[];events=[];delete=[];tables={};counts=[]
    tests=np.zeros((200,3))
    check=pd.read_csv('Results/V220/windows.csv',index_col=0)
    for tag in TRAIN+['offset_225','validation']:
        days,j,y,l,p,den,b,r,m=panel((z,a,f),tag)
        y=y.astype(np.int64)
        B=m['V216']
        U=scale*np.tanh(x/scale)
        sc={k:m[k] for k in N}
        sc.update(mild=B-.25*g*x,bound=B-.5*g*U,bound_fixed=B-.25*U,pure=B-.5*(g-.5)*x)
        np.testing.assert_allclose(sc['wing'],B-.5*g*x,atol=1.e-13)
        if tag in TRAIN[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=days[j],y=y,**{k:v[days][j]+l for k,v in sc.items()})))
        if tag=='early':
            assert np.array_equal(days,np.arange(50,275))
            idx=np.arange(len(days))
            for group in (g[days]<.5,g[days]>=.5):
                for sub in (np.ones(len(r),bool),r<=.2,r>=.8):
                    mask=group&sub&(days<250)
                    counts.append([int(mask.sum()),g[days][mask].mean(),x[days][mask].mean(),r[mask].mean()])
        for k,v in sc.items():
            s=v[days]
            T=matrix(s[j]+l,y,b,p);q=auc(T,den)
            if k=='V216':base=T
            if k in ['V216','V220']:
                assert abs(q-check.at['smooth_X' if k=='V216' else 'scale50',tag])<1e-10
            rows.append(dict(tag=tag,name=k,auc=q))
            if tag=='early':
                tables[k]=T
                for i in range(9):
                    mask=idx//25!=i
                    subset=np.outer(mask,mask)
                    delete.append(dict(name=k,start=50+25*i,delta=auc(T,den,subset)-auc(base,den,subset)))
            if tag in ['early','validation','offset_225']:
                for cut in [.15,.20,.25]:
                    dn=r<=cut;up=r>=1-cut
                    if tag=='early':dn&=days<250;up&=days<250
                    mask=np.outer(up,dn)
                    gap=12 if tag=='early' else 0
                    ix=(mask|mask.T)&(abs(days[:,None]-days)>=gap)
                    d=np.sign(s[up,None]-s[dn])
                    events.append(dict(tag=tag,name=k,cut=cut,up=up.sum(),down=dn.sum(),day=(d.mean()+1)/2 if d.size else np.nan,gap=gap,pairs=ix.sum()//2,weighted=auc(T,den,ix),delta=auc(T,den,ix)-auc(base,den,ix)))
        if tag in TRAIN[:3]:
            for h in range(len(tests)):
                gg=g[days].copy()
                if h:gg=rng.permuted(gg.reshape(2,25),axis=1).ravel()
                s=B[days]-.5*gg*x[days]
                tests[h,TRAIN.index(tag)]=auc(matrix(s[j]+l,y,b,p),den)
        if tag=='early':
            for size,num in [(200,5),(225,5),(225,18)]:
                ix=draw(np.ones(size),num,16384,202*num+size+50,g=12)
                assert (np.diff(np.sort(ix,axis=1),axis=1)>=12).all()
                def total(t):return t[ix[:,:,None],ix[:,None,:]].sum((1,2))
                ds=total(den)
                bb=total(base)/ds
                for k,T in tables.items():
                    q=total(T)/ds
                    for cutoff in ([0,.65] if num==5 else [0]):
                        gain=(q-bb)[bb>=cutoff]
                        stress.append(dict(size=size,num=num,cut=cutoff,n=len(gain),name=k,mean=gain.mean(),win=(gain>0).mean(),p05=np.quantile(gain,.05),drop=(gain<-.01).mean()))
            w=rng.multinomial(8,np.ones(8)/8,4096).repeat(25,axis=1).astype(float)
            def bulk(T):return np.sum((w@T[:200,:200])*w,axis=1)
            boots=pd.DataFrame({k:bulk(t-base)/bulk(den) for k,t in tables.items()})
            boots['vs_fixed']=boots.wing-boots.three_quarters
            boots.quantile([.025,.5,.975]).T.to_csv(D/'resample.csv')
        print(tag,flush=True)
    pd.DataFrame(counts,columns=['n','mean_gate','mean_x','mean_rate'],index=['low_all','low_down','low_up','high_all','high_down','high_up']).to_csv(D/'state.csv')
    pd.DataFrame(tests,columns=TRAIN[:3]).to_csv(D/'shuffles.csv',index=False)
    print('permutation actual,mean,p',tests[0].mean(),tests[1:].mean(),(tests.mean(1)>=tests[0].mean()).mean())
    t=pd.DataFrame(rows).pivot(index='name',columns='tag',values='auc')
    t['main']=t[TRAIN[:3]].mean(axis=1);t['off']=t[TRAIN[3:6]].mean(axis=1)
    t.to_csv(D/'windows.csv')
    print(t[['main','off','early','frozen','offset_225','validation']].round(6).to_string())
    for file,arr in [('stress',stress),('events',events),('delete',delete)]:
        pd.DataFrame(arr).to_csv(D/(file+'.csv'),index=False)
    allp=pd.concat(past)
    tr=allp[allp.day<=248];val=allp[allp.day>=250].copy()
    assert len(tr)==474005 and len(val)==79904
    cal=[];directions=[]
    for k in sc:
        A=np.column_stack([np.ones(len(tr)),tr[k]])
        def fun(coef):
            h=A@coef
            return np.mean(np.logaddexp(0,h)-tr.y.values*h),A.T@(expit(h)-tr.y.values)/len(h)
        fit=minimize(fun,[0.,1.],jac=True,method='BFGS',tol=1e-10)
        a,b=fit.x
        assert b>0 and np.linalg.norm(fit.jac)<1e-7
        val['pred']=expit(a+b*val[k])
        assert abs(roc_auc_score(val.y,val.pred)-t.at[k,'validation'])<1e-10
        dd=val.groupby('day')[['y','pred']].mean()
        for cut in [.15,.2,.25]:
            up=dd.y>=1-cut;down=dd.y<=cut;pred=dd.pred>=.5
            directions.append(dict(name=k,cut=cut,up=up.sum(),hit_up=(pred&up).sum(),down=down.sum(),hit_down=(~pred&down).sum(),hits=(pred==(dd.y>=.5)).sum()))
        cal.append(dict(name=k,intercept=a,slope=b,brier=((val.y-val.pred)**2).mean(),mean=val.pred.mean()))
        if k in ['wing','V216','V220','three_quarters']:
            if k=='V216':output=dd[['y']].copy()
            output[k]=dd.pred
    pd.DataFrame(cal).to_csv(D/'mapping.csv',index=False,float_format='%.17g')
    pd.DataFrame(directions).to_csv(D/'directions.csv',index=False)
    output['gate']=g[250:]
    output.to_csv(D/'validation_days.csv')
if __name__=='__main__':
    with threadpool_limits(1):run()
