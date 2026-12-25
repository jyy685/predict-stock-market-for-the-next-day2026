"""Independent edge controls and bounded dispersion alternatives. No Test or live scoring."""
from review_v227 import selected,inputs,np,pd,Path,pct,draw,auc,matrix,threadpool_limits,TRAIN,fit,expit
from sklearn.metrics import roc_auc_score
D=Path('Results/V228');E=Path('Results/V229')
def run():
    db=inputs(True);z=db[0][0];field=db[1];spread=db[3].values
    e=pd.read_csv(D/'analyst.csv',index_col=0,float_precision='round_trip')
    sign=np.sign(e.late.values);w=.5/np.sqrt(z.n.values-1)
    change=e.change.values
    net=pct(change*sign)
    rng=np.random.default_rng(228)
    perm=[]
    for i in range(200):
        side=sign.copy()
        if i:side[50:]=rng.permuted(sign[50:].reshape(-1,25),axis=1).ravel()
        perm.append(w*pct(change*side))
    ref=pd.read_csv('Results/V227/windows.csv',index_col=0)
    rows=[];risk=[];delblock=[];past=[];trials=[];loo=[]
    for tag in TRAIN+['offset_225','validation']:
        d,j,y,l,p,den,b,r,m=selected(db,tag)
        V=m['V224'];U=m['V223']
        np.testing.assert_allclose(m['V224_net'],V+w*net,rtol=0,atol=1e-13)
        sc={k:m[k] for k in ['V216','V223','V224','V216_net','V224_net','V224_both']}
        for key in ['degree','excess','sync','past']:
            sc[key]=V+w*pct(e[key].values*sign)
        for key in ['industry','shareholder']:
            sc[key]=V+(m[key]-m['V216'])
        sc['reverse']=V-w*net
        sc['sign_only']=V+w*pct(sign)
        sc['change_only']=V+w*pct(change)
        sc['continuous']=V+w*pct(e.late.values*change)
        sc['net_no_spread']=U+w*net
        diff=V-U
        prefix=99 if tag=='frozen' else d.min()-1
        log=np.log(spread)
        std=(log-log[:prefix].mean())/log[:prefix].std()
        clip=std.clip(std[:prefix].min(),std[:prefix].max())
        for name,q in [('half',.5),('high',std>0),('low',std<0),('outer',1-1/np.maximum(1,abs(clip)))]:
            sc['net_'+name]=U+w*net+diff*q
        if tag in TRAIN[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=d[j],y=y,**{k:v[d][j]+l for k,v in sc.items() if k in ['V216','V224_net'] or k.startswith('net_')})))
        if tag=='early':
            ids={(n,k):draw(np.ones(n),k,16384,227+k,g=12) for n,k in [(225,18),(225,5),(200,5),(200,16)]}
        anchor=matrix(V[d][j]+l,y,b,p)
        for name,v in sc.items():
            s=v[d];T=matrix(s[j]+l,y,b,p)
            if name=='V216':base=T
            if name=='V224':np.testing.assert_array_equal(T,anchor)
            q=auc(T,den)
            if name in ['V216','V223','V224','V224_net','V224_both','V216_net']:
                assert abs(q-ref.at[name,tag])<1e-11
            far=np.outer(r>=.8,r<=.2);far=far|far.T
            if tag=='early':far&=np.outer(d<250,d<250)&(abs(d[:,None]-d)>=12)
            rows.append(dict(name=name,tag=tag,auc=q,ext=auc(T,den,far)))
            if tag=='validation':
                for date in d:
                    ix=np.outer(d!=date,d!=date)
                    loo.append(dict(name=name,removed=date,vs216=auc(T-base,den,ix),vs224=auc(T-anchor,den,ix)))
            if tag=='early':
                for start in range(50,250,25):
                    keep=(d<250)&((d<start)|(d>=start+25))
                    mask=np.outer(keep,keep)
                    delblock.append(dict(name=name,start=start,delta=auc(T-base,den,mask)))
                for (n,k),ix in ids.items():
                    def sub(A):return A[ix[:,:,None],ix[:,None,:]].sum((1,2))
                    aa=sub(T)/sub(den);bb=sub(base)/sub(den)
                    for threshold in ([0,.65] if k==5 else [0]):
                        g=(aa-bb)[bb>=threshold]
                        risk.append(dict(name=name,size=n,k=k,threshold=threshold,n=len(g),mean=g.mean(),win=(g>0).mean(),p05=np.quantile(g,.05),drop=(g<-.01).mean()))
        print(tag,flush=True)
    pd.DataFrame(loo).to_csv(E/'delete_day.csv',index=False)
    pd.DataFrame(delblock).to_csv(E/'delete_block.csv',index=False)
    results=pd.DataFrame(rows);results.to_csv(E/'panels.csv',index=False)
    risk=pd.DataFrame(risk);risk.to_csv(E/'stress.csv',index=False)
    win=results.pivot(index='name',columns='tag',values='auc')
    win['main']=win[TRAIN[:3]].mean(1);win['off']=win[TRAIN[3:6]].mean(1)
    win['min1']=pd.DataFrame(loo).groupby('name').vs216.min()
    win['minblock']=pd.DataFrame(delblock).groupby('name').delta.min()
    for k in [5,16,18]:
        a=risk[(risk.k==k)&(risk.threshold==(.65 if k==5 else 0))&(risk['size']==(200 if k==16 else 225))].set_index('name')
        win['avg'+str(k)]=a['mean'];win['win'+str(k)]=a.win
    df=pd.concat(past);tr=df[df.day<=248];va=df[df.day>=250]
    for key in df.columns[2:]:
        a,k=fit(tr[key].values,tr.y.values);assert k>0
        prob=expit(a+k*va[key]);va_day=prob.groupby(va.day).mean();gt=va.groupby('day').y.mean()
        win.loc[key,'up']=((va_day>=.5)&(gt>=.8)).sum()
        win.loc[key,'down']=((va_day<.5)&(gt<=.2)).sum()
        assert abs(roc_auc_score(va.y,prob)-win.at[key,'validation'])<1e-11
    win.to_csv(E/'summary.csv')
    print(win[['main','off','validation','min1','avg5','avg18','win18','up','down']].round(5).to_string(),flush=True)
    for tag in TRAIN[:3]+['validation']:
        d,j,y,l,p,den,b,r,m=selected(db,tag)
        for h,noise in enumerate(perm):
            s=(m['V224']+noise)[d]
            q=auc(matrix(s[j]+l,y,b,p),den)
            if not h:assert abs(q-win.at['V224_net',tag])<1.e-11
            trials.append(dict(rep=h,tag=tag,delta=q-win.at['V224',tag]))
    perm=pd.DataFrame(trials).pivot(index='rep',columns='tag',values='delta')
    perm['main']=perm[TRAIN[:3]].mean(axis=1)
    perm.to_csv(D/'permute.csv')
    print(perm.iloc[0],perm.iloc[1:].mean(),(perm>=perm.iloc[0]).mean())
if __name__=='__main__':
    with threadpool_limits(1):run()

