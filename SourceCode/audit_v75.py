"""Post-hoc Train-only diagnostics. No deployment."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from cycle_v75 import load,OUT,fit,metrics,threadpool_limits

def check(g):
    g=g.sort_values('feature012')
    lo=g.feature012.min()
    g=g[(abs(g.v_ret)>.0)&(abs(g.v_ret)<.14999)&(g.liq>25)&(g.v_range<.299999)]
    s,t,r,l,b,h,stock=g[['feature012','turn','v_ret','liq','v_bounce','v_pullback','Stk_enc']].to_numpy().T
    s=s-lo
    fitset=stock%2==0
    obs=~fitset
    def gap(z,ll):
        return np.log((s+z[0])*(t+z[1])*ll/np.abs(r))-z[2]
    q=least_squares(lambda z:gap(z,l)[fitset],[.004,30,14],bounds=(0,np.inf),loss='soft_l1',f_scale=.01)
    def cover(ll):
        relative=np.exp(-gap(q.x,ll))-1
        tol=.001+.5/ll
        return ((relative>=-b/(1+r)-tol)&(relative<=h/(1+r)+tol))[obs].mean()
    rng=np.random.default_rng(751216)
    j=np.where(obs)[0]
    fake=l.copy()
    for ids in np.array_split(j,10):
        fake[ids]=rng.permutation(fake[ids])
    return dict(n=obs.sum(),cap=q.x[0],turn=q.x[1],log_scale=q.x[2],cover=cover(l),fake=cover(fake))

def run():
    a=pd.read_csv(OUT/'inputs.csv',index_col=0)
    assert (a.flat_gap.lt(-2)==a.elapsed.eq(1)).all()
    x=load()
    v=pd.read_parquet('outputs/v14/Train_features.parquet',columns=['sample_id','v_bounce','v_pullback'])
    use=x[x.date_enc.isin(a.index[a.elapsed==1])].merge(v,on='sample_id',validate='1:1')
    h=pd.DataFrame([dict(date_enc=d,**check(g)) for d,g in use.groupby('date_enc')])
    h.to_csv(OUT/'reset.csv',index=False)
    print(h.round(4).to_string(index=False),h.mean())
    t=pd.read_parquet('Train.parquet',columns=['date_enc','label']).groupby('date_enc').label.agg(['sum','size','mean'])
    e=a.elapsed.to_numpy()
    z=np.column_stack([np.cos(e*np.pi/10),np.sin(e*np.pi/10)])
    rows=[]
    for start in [100,150,200,75,125,175,0]:
        k=start-1 if start else 99
        q=np.arange(start,start+50) if start else np.arange(150,250)
        for name,s in [('late',e[q]),('phase',fit(z,t['mean'].to_numpy(),k,q))]:
            rows.append(dict(start=start,name=name,**metrics(s,t['sum'].to_numpy()[q],t['size'].to_numpy()[q])))
    y=pd.DataFrame(rows)
    y.to_csv(OUT/'oracle.csv',index=False)
    print(y.to_string(index=False))
    print(y[y.start.isin([100,150,200])].groupby('name').auc.mean())

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
