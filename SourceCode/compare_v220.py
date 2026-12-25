"""Rolling historical assessment only. No test inputs."""
from audit_v218 import raw,proxies,pred,factors
from ranks_v209 import TAGS
from confidence_v191 import matrix,draw
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
D=Path('Results/V220')
def compare():
    a=raw();f,b=proxies(a);x,q=factors(a)
    rows=[];risks=[];past=[];tables={}
    ref=pd.read_csv('Results/V219/replay.csv').query("history=='original'").set_index('tag')
    for tag in TAGS:
        d,y,v194,X,v,m,w=pred(a,f,b,x,tag)
        add=w*(v+np.tanh(2*m)+q.Q.values[d]/2)
        z=X+add
        scores={'V194':v194,'V205':z,'smooth_X':z+w*(q.smooth.values[d]-q.x.values[d])/4,
            'weaker_X':z-w*q.x.values[d]/2,'scale75':.75*X+add,'scale50':.5*X+add,
            'width6':X+3*(v194-X)}
        if tag in TAGS[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=d,y=y,**scores)))
        if tag=='early':
            days,i,n=np.unique(d,return_inverse=True,return_counts=True)
            p=np.bincount(i,weights=y).astype(np.int64)
            den=np.outer(p,n-p)
            starts=np.r_[0,n.cumsum()]
            o=np.lexsort((v,d))
            Y=y[o].astype(np.int64)
            assert np.array_equal(days,np.arange(50,275))
        for name,s in scores.items():
            auc=roc_auc_score(y,s)
            rows.append(dict(tag=tag,name=name,auc=auc))
            if name in ref.columns:assert abs(auc-ref.at[tag,name])<1e-11
            if tag=='early':
                tables[name]=matrix(s[o],Y,starts,p)
                assert abs(tables[name].sum()/den.sum()-auc)<1e-11
    tab=pd.DataFrame(rows).pivot(index='name',columns='tag',values='auc')
    tab['main']=tab[TAGS[:3]].mean(axis=1)
    tab['off']=tab[['offset_75','offset_125','offset_175']].mean(axis=1)
    print(tab.round(6).to_string(),flush=True);tab.to_csv(D/'windows.csv')
    for size,count in [(200,5),(225,5),(225,18)]:
        ix=draw(np.ones(size),count,16384,202*count+size+50,g=12)
        def total(z):return z[ix[:,:,None],ix[:,None,:]].sum((1,2))
        rate={k:total(t)/total(den) for k,t in tables.items()}
        for key,pick in [('all',np.ones(len(ix),bool)),('strong',rate['V194']>=.65)]:
            if not pick.any():continue
            for name,h in rate.items():
                g=(h-rate['V194'])[pick]
                risks.append(dict(size=size,count=count,group=key,N=len(g),name=name,avg=g.mean(),win=(g>0).mean(),p05=np.quantile(g,.05),drop01=(g<-.01).mean(),vs216=(h-rate['smooth_X'])[pick].mean()))
    r=pd.DataFrame(risks);r.to_csv(D/'stress.csv',index=False)
    print(r.query("(group=='strong' and count==5) or (count==18 and group=='all')").round(5).to_string(index=False))
    a=pd.concat(past);tr=a[a.day<=248];val=a[a.day>=250]
    assert len(tr)==474005
    cal=[]
    for name in scores:
        u=np.column_stack([np.ones(len(tr)),tr[name]])
        y=tr.y.values
        def fun(par):
            h=u@par
            return np.mean(np.logaddexp(0,h)-y*h),u.T@(expit(h)-y)/len(y)
        fit=minimize(fun,[0.,1.],jac=True,method='BFGS',tol=1.e-10)
        h,k=fit.x
        assert k>0 and np.linalg.norm(fit.jac)<1e-7
        p=expit(h+k*val[name])
        assert abs(roc_auc_score(val.y,p)-tab.at[name,'validation'])<1e-12
        cal.append(dict(name=name,intercept=h,slope=k,brier=((val.y-p)**2).mean(),mean=p.mean()))
    c=pd.DataFrame(cal);c.to_csv(D/'mapping.csv',index=False,float_format='%.17g')
    print(c.round(7).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):compare()

