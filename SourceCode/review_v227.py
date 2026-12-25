"""Preselected comparisons and absolute direction checks. No submissions or test snapshots."""
from screen_v226 import *
from scipy.optimize import minimize
from itertools import combinations
from confidence_v191 import draw
F=Path('Results/V227')
def selected(db,tag):
    d,j,y,l,p,den,b,r,m=get(db,tag)
    f=db[1];w=1/np.sqrt(db[0][0].n.values-1)
    terms={'net':m['sync_late+']-m['V216'],'size':m['size_asym-']-m['V216']}
    terms['both']=.5*(terms['net']+terms['size'])
    out={k:m[k] for k in ['V216','V223','V224']}
    for base in ['V216','V224']:
        for name,v in terms.items():out[base+'_'+name]=m[base]+v
    for k in ['analyst_change+','analyst_late+','raw_asym-','replace_actual','replace_null32','replace_excess32','null32side-','excess32C+']:
        out[k]=m[k]
    for key in ['shareholder','industry']:
        out[key]=m['V216']+.5*w*pct(f[key+'_change']*np.sign(f[key+'_late']))
    return d,j,y,l,p,den,b,r,out
def fit(x,y):
    X=np.column_stack([np.ones(len(x)),x])
    def fun(h):
        a=X@h
        return np.mean(np.logaddexp(0,a)-y*a),X.T@(expit(a)-y)/len(y)
    res=minimize(fun,[0.,1.],method='BFGS',jac=True,tol=1e-10)
    assert np.linalg.norm(res.jac)<1e-7
    return res.x
def review():
    db=inputs(True);rows=[];ev=[];past=[];loo=[];risk=[];parts=[];boots=[];daydiag=[]
    check=pd.read_csv('Results/V224/windows.csv',index_col=0)
    for tag in TRAIN+['offset_225','validation']:
        d,j,y,l,p,den,b,r,sc=selected(db,tag)
        if tag in TRAIN[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=d[j],y=y,**{k:v[d][j]+l for k,v in sc.items()})))
        if tag=='early':
            assert np.array_equal(d,np.arange(50,275))
            ids={k:draw(np.ones(len(d)),k,16384,227+k,g=12) for k in [5,18]}
            rng=np.random.default_rng(227)
            weights=rng.multinomial(8,np.ones(8)/8,4096).repeat(25,axis=1).astype(float)
            def boot(A):return np.sum((weights@A[:200,:200])*weights,axis=1)
        if tag=='validation':
            cuts=[(i,) for i in range(25)]+list(combinations(range(25),2))
            mask=np.array([~np.isin(np.arange(25),z) for z in cuts],float)
            def total(A):return np.sum((mask@A)*mask,axis=1)
        for name,v in sc.items():
            s=v[d];scores=s[j]+l;T=matrix(scores,y,b,p)
            if name=='V216':base=T
            a=auc(T,den)
            if name in ['V216','V223','V224']:
                assert abs(a-check.at['spread_bounded' if name=='V224' else name,tag])<1.e-11,(tag,name)
            if tag=='validation':
                assert abs(a-roc_auc_score(y,scores))<1e-11
                val=total(T)/total(den)
                gain=total(T-base)/total(den)
                for i,z in enumerate(cuts):
                    loo.append(dict(name=name,drop=len(z),excluded='-'.join(str(d[k]) for k in z),auc=val[i],gain=gain[i]))
                assert np.allclose(T.diagonal(),base.diagonal())
                for i,date in enumerate(d):
                    diff=(T-base)
                    # Attribute half of both cross-day order contributions to each day.
                    parts.append(dict(name=name,day=date,rate=r[i],score=s[i],credit=(diff[i,:].sum()+diff[:,i].sum())/(2*den.sum())))
            if tag in ['early','validation','offset_225']:
                sel=d<250 if tag=='early' else np.ones(len(r),bool)
                for cut in [.15,.2,.25]:
                    pos=(r>=1-cut)&sel;neg=(r<=cut)&sel
                    dist=abs(d[:,None]-d)>=(12 if tag=='early' else 0)
                    cross=np.outer(pos,neg)
                    pick=dist&(cross|cross.T)
                    ev.append(dict(name=name,tag=tag,cut=cut,pairs=pick.sum()//2,day=extreme(s[sel],r[sel],cut),conditional=auc(T,den,pick),delta=auc(T-base,den,pick)))
            if tag=='early':
                z=boot(T-base)/boot(den)
                boots.append(dict(name=name,mean=z.mean(),low=np.quantile(z,.025),high=np.quantile(z,.975)))
                for num,ix in ids.items():
                    def sub(A):return A[ix[:,:,None],ix[:,None,:]].sum((1,2))
                    bb=sub(base)/sub(den)
                    delta=sub(T-base)/sub(den)
                    for cut in ([0,.65] if num==5 else [0]):
                        gain=delta[bb>=cut]
                        risk.append(dict(name=name,num=num,cut=cut,n=len(gain),mean=gain.mean(),win=(gain>0).mean(),p05=np.quantile(gain,.05),drop=(gain<-.01).mean()))
            rows.append(dict(name=name,tag=tag,auc=a))
        print(tag,flush=True)
    for k,data in [('events',ev),('deletion',loo),('stress',risk),('credit',parts),('blocks',boots)]:
        pd.DataFrame(data).to_csv(F/(k+'.csv'),index=False)
    win=pd.DataFrame(rows).pivot(index='name',columns='tag',values='auc')
    win['main']=win[TRAIN[:3]].mean(axis=1);win['off']=win[TRAIN[3:6]].mean(axis=1)
    win.to_csv(F/'windows.csv')
    df=pd.concat(past);tr=df[df.day<=248];va=df[df.day>=250]
    assert len(tr)==474005 and len(va)==79904 and tr.day.min()==100 and tr.day.nunique()==149
    trd=tr.groupby('day').mean();vd=va.groupby('day').mean();cal=[]
    for name in sc:
        fits={'stock':fit(tr[name].values,tr.y.values),'day':fit(trd[name].values,trd.y.values),'majority':fit(trd[name].values,(trd.y.values>=.5).astype(float))}
        for how,(h,k) in fits.items():
            assert k>0,(name,how,k)
            if how=='stock':
                q=expit(h+k*va[name])
                prob=q.groupby(va.day).mean()
                brier=((q-va.y)**2).mean()
            else:prob=expit(h+k*vd[name]);brier=np.nan
            gt=vd.y;up=gt>=.8;dn=gt<=.2;pred=prob>=.5
            cal.append(dict(name=name,how=how,intercept=h,slope=k,brier=brier,avg=prob.mean(),actual=gt.mean(),up=int((up&pred).sum()),down=int((dn&~pred).sum()),hits=(pred==(gt>=.5)).sum()))
            for date in vd.index:
                daydiag.append(dict(name=name,how=how,day=date,rate=gt[date],score=vd.at[date,name],prob=prob[date],predict=int(pred[date])))
    pd.DataFrame(daydiag).to_csv(F/'perday.csv',index=False)
    cal=pd.DataFrame(cal);cal.to_csv(F/'direction.csv',index=False)
    l=pd.DataFrame(loo)
    tab=win[['main','off','frozen','validation']].join(cal[cal.how=='stock'].set_index('name')[['avg','brier','up','down','hits']])
    for count in [1,2]:
        s=l[l['drop']==count].groupby('name').gain
        tab['min'+str(count)]=s.min()
        tab['wins'+str(count)]=s.apply(lambda x:(x>0).sum())
    tab['drop257']=l[l.excluded=='257'].set_index('name').gain
    evt=pd.DataFrame(ev)
    for tag in ['early','validation']:
        tab['ext_'+tag]=evt[(evt.tag==tag)&(evt.cut==.2)].set_index('name').delta
    ref=pd.read_csv('Results/V224/diagnostics.csv',index_col=0)
    for name,k in [('V216','V216'),('V223','V223'),('V224','spread_bounded')]:
        np.testing.assert_allclose(tab.loc[name,['avg','brier','up','down']],ref.loc[k,['avg','brier','hit_up','hit_down']].values,rtol=0,atol=1e-7)
    tab.to_csv(F/'summary.csv')
    print(tab[['main','off','validation','up','down','min1','wins2','ext_early','ext_validation']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):review()
