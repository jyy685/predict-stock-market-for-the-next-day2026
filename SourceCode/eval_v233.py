"""Review shortlist. Historical Train and Validation only."""
from lead_v232 import *
from review_v227 import draw,fit,expit
from scipy.optimize import minimize
D=Path('Results/V233')
def terms(f):
    out={}
    for k in [25,20,30]:
        raw=raw_signals(f,k)
        a,b,c=[pct(raw[key])*direction for key,direction in [('large_wave',1),('analyst_turn',-1),('large_cross',1)]]
        if k==25:
            out.update(wave=a,lag=b,cross=c,duo=(b+c)/2,trio=(a+b+c)/3,rev_wave=-a,rev_lag=-b,rev_cross=-c)
        else:
            for name,v in zip(['wave','lag','cross','trio'],[a,b,c,(a+b+c)/3]):out[name+str(k)]=v
    return out
def warning(db):
    a,f,y=db
    b=a[0][0].breadth.values
    L=[f['25'+g+str(i)].values-f['25O'+str(i)].values for g in 'ASB' for i in [0,1,2,'_loc']]
    M=np.column_stack([np.average([f['25'+g+str(i)].values for g in G],axis=0,weights=[f['25'+g+'_n'].values for g in G]) for i in [0,1,2]])
    target=(y.market.values<=.2).astype(float)
    rows=[]
    for t in [100,150,200,250]:
        ix=np.arange(len(b));tr=(ix<t-1)&(b>.2);va=(ix>=t)&(ix<t+50)&(b>.2)
        for key,x in [('breadth',M),('groups',np.column_stack([M,*L]))]:
            X=(x-x[tr].mean(0))/x[tr].std(0)
            X=np.column_stack([np.ones(len(X)),X])
            def obj(u):
                v=X[tr]@u
                return np.mean(np.logaddexp(0,v)-target[tr]*v)+.05*(u[1:]@u[1:]),X[tr].T@(expit(v)-target[tr])/tr.sum()+.1*np.r_[0,u[1:]]
            z=minimize(obj,np.zeros(X.shape[1]),jac=True,tol=1.e-9)
            assert np.linalg.norm(z.jac)<1.e-6
            p=expit(X@z.x)
            cut=np.quantile(p[tr],.8)
            for d in ix[va]:rows.append(dict(name=key,start=t,day=d,prob=p[d],threshold=cut,flag=int(p[d]>=cut),down=target[d]))
    out=pd.DataFrame(rows);out.to_csv(D/'warnings.csv',index=False)
    checks=[]
    for key,d in out.groupby('name'):
        for t in [100,150,200,250,0]:
            h=d[d.start==t] if t else d[d.start<250]
            checks.append(dict(name=key,start=t,n=len(h),events=int(h.down.sum()),alerts=h.flag.sum(),tp=int(h.flag@h.down),fp=int(h.flag@(1-h.down)),auc=roc_auc_score(h.down,h.prob),brier=((h.prob-h.down)**2).mean()))
    t=pd.DataFrame(checks);t.to_csv(D/'warning_stats.csv',index=False);print(t.round(5).to_string(index=False),flush=True)
def run():
    db=data(True);timing(db,True);warning(db)
    terms0=terms(db[1])
    rows=[];past=[];risk=[];delete=[];events=[]
    check=pd.read_csv('Results/V230/windows.csv',index_col=0)
    for tag in TRAIN+['offset_225','validation']:
        d,j,y,l,p,den,b,r,w,sc=get(db,tag)
        now=db[0][0][0].breadth.values[d]>.2
        sc.update({k:sc['V230']+w*v for k,v in terms0.items()})
        sc['zero_trio']=sc['zero']+w*terms0['trio']
        if tag in TRAIN[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=d[j],y=y,**{k:s[d][j]+l for k,s in sc.items()})))
        if tag=='early':samples={k:draw(np.ones(225),k,16384,227+k,g=12) for k in [5,18]}
        for name,s in sc.items():
            v=s[d];T=matrix(v[j]+l,y,b,p);q=auc(T,den)
            if name=='V216':R=T
            if name=='V230':
                base=T
                assert abs(q-check.at['half_degree',tag])<1e-11
            rows.append(dict(name=name,tag=tag,auc=q,down=da(v,r<=.2),onset=da(v[now],r[now]<=.2)))
            if tag in ['validation','early']:
                sel=d<250 if tag=='early' else np.ones(len(d),bool)
                for th in [.15,.2,.25]:
                    mask=np.outer((r>=1-th)&sel,(r<=th)&sel);mask=mask|mask.T
                    if tag=='early':mask&=abs(d[:,None]-d)>=12
                    events.append(dict(name=name,tag=tag,cut=th,auc=auc(T,den,mask)))
            if tag=='validation':
                np.testing.assert_allclose(q,roc_auc_score(y,v[j]+l),atol=1e-11)
                if name!='V216':
                    for date in d:
                        idx=np.outer(d!=date,d!=date)
                        delete.append(dict(name=name,date=date,vs216=auc(T-R,den,idx),vs230=auc(T-base,den,idx)))
            if tag=='early' and name!='V216':
                for num,ix in samples.items():
                    def sub(A):return A[ix[:,:,None],ix[:,None,:]].sum((1,2))
                    g=sub(T-R)/sub(den);h=sub(T-base)/sub(den)
                    if num==5:
                        keep=sub(R)/sub(den)>=.65
                        g=g[keep];h=h[keep]
                    risk.append(dict(name=name,k=num,mean=g.mean(),win=(g>0).mean(),p05=np.quantile(g,.05),avg230=h.mean(),win230=(h>0).mean()))
        print(tag,flush=True)
    for k,v in [('folds',rows),('delete',delete),('stress',risk),('events',events)]:pd.DataFrame(v).to_csv(D/(k+'.csv'),index=False)
    t=pd.DataFrame(rows);win=t.pivot(index='name',columns='tag',values='auc')
    win['main']=win[TRAIN[:3]].mean(1);win['off']=win[TRAIN[3:6]].mean(1)
    win.to_csv(D/'windows.csv')
    df=pd.concat(past);tr=df[df.day<=248];va=df[df.day>=250];assert len(tr)==474005
    maps=[];daily=[]
    for name in sc:
        h,k=fit(tr[name].values,tr.y.values);assert k>0
        prob=expit(h+k*va[name]);mean=prob.groupby(va.day).mean();rate=va.groupby('day').y.mean()
        assert abs(roc_auc_score(va.y,prob)-win.at[name,'validation'])<1.e-10
        today=db[0][0][0].breadth.loc[mean.index]
        maps.append(dict(name=name,intercept=h,slope=k,brier=((prob-va.y)**2).mean(),up=((mean>=.5)&(rate>=.8)).sum(),down=((mean<.5)&(rate<=.2)).sum(),
            onset_hit=((mean<.5)&(rate<=.2)&(today>.2)).sum(),hits=((mean>=.5)==(rate>=.5)).sum()))
        for i in mean.index:daily.append(dict(name=name,day=i,prob=mean[i],actual=rate[i],today=today[i]))
    pd.DataFrame(daily).to_csv(D/'daily.csv',index=False)
    maps=pd.DataFrame(maps).set_index('name');maps.to_csv(D/'mapping.csv',float_format='%.17g')
    u=win[['main','off','frozen','validation']].join(maps[['up','down','onset_hit','hits','brier']])
    u=u.join(pd.DataFrame(delete).groupby('name')[['vs216','vs230']].min())
    u=u.join(t[t.tag=='validation'].set_index('name')[['down','onset']].add_prefix('auc_'))
    u=u.join(pd.DataFrame(risk).pivot(index='name',columns='k',values='mean').add_prefix('avg'))
    u.to_csv(D/'summary.csv');print(u.round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
