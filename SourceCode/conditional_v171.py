"""Matched-date analysis and frozen conditional quantiles, historical only."""
from adjust_v167 import *
from mirror_v169 import panel as mirror
from imbalance_v165 import labels
from design_v129 import draw
ROOT=Path('Results/V171')
def factors():
    return pd.concat([panel().iloc[:,:4],mirror()[['move.end','move.body','move.eff']]],axis=1)
def conditional(f,o,days):
    a=history().b
    h=a-.5
    train=np.arange(o-1)
    assert min(days)>=o and o<=250
    def resid(cols,which):
        x=f[cols].to_numpy()
        mat=np.stack([np.ones(len(h)),abs(h),h],axis=1)[:,:which]
        if which:
            coef=np.linalg.lstsq(mat[train],x[train],rcond=None)[0]
            x=x-mat@coef
        return np.mean([pct(v[train],v[days]) for v in x.T],axis=0)
    x=f.columns
    u=pd.DataFrame(dict(original=resid(x[:4],0),distance=resid(x[:4],2),both=resid(x[:4],3),
        mirror=resid(x[4:],3)),index=days)
    mixed=a.loc[days].between(.2,.8)
    return .15*pd.concat([u.mul(w,axis=0).add_suffix('.'+k) for k,w in [('mixed',mixed),('tail',~mixed)]],axis=1)
def matches(f):
    a=history().b
    y=pd.concat([labels(t) for t in ('Train','Validation')])
    b=y['sum']/y['size']
    rows=[]
    for i,j in [(0,49),(50,99),(100,149),(150,199),(200,249),(50,249),(250,274)]:
        u=a.loc[i:j];v=b.loc[i:j]
        ex=(v<.2)|(v>.8)
        rows.append(dict(start=i,end=j,corr=u.corr(v),same=np.mean((u>.5)==(v>.5)),next_extreme=int(ex.sum()),
                    extreme_same=np.mean((u[ex]>.5)==(v[ex]>.5)),corr_end=u.corr(f.loc[i:j,'move.end']),corr_eff=u.corr(f.loc[i:j,'move.eff'])))
    r=pd.DataFrame(rows)
    print(r.round(4).to_string(index=False),flush=True)
    r.to_csv(ROOT/'regime.csv',index=False)
    t=ref('long_early');d=t.days
    s=f.loc[d].copy()
    s['retained']=a.loc[d];s['b_abs']=abs(a.loc[d]-.5)
    dist=abs(d[:,None]-d[None,:])>=12
    u=a.loc[d].to_numpy()
    eq=abs(u[:,None]-u[None,:])<=.05
    last=d>=250
    rows=[]
    for name,m in [('train',~last[:,None]&~last[None,:]),('cross',last[:,None]!=last[None,:]),('validation',last[:,None]&last[None,:])]:
        for cond,mask in [('full',dist&m),('matched',dist&m&eq)]:
            i,j=np.where(mask)
            den=t.den[i,j]
            refauc=t.wins[0,i,j].sum()/den.sum()
            for k,v in s.items():
                x=v.to_numpy()
                ac=(den@(.5+.5*np.sign(x[i]-x[j])))/den.sum()
                rows.append(dict(period=name,cond=cond,pairs=len(i)//2,field=k,auc=ac,reference=refauc))
    pd.DataFrame(rows).to_csv(ROOT/'matched.csv',index=False)
def check(f,keys):
    o,t,y,j,b,q=inputs('early')
    s=conditional(f,o,t.days)
    u=history().b.loc[t.days].to_numpy()
    eq=abs(u[:,None]-u[None,:])<=.05
    mask=(abs(t.days[:,None]-t.days[None,:])>=12)&eq
    rng=np.random.default_rng(171)
    ix=draw(np.ones(len(t.days)),18,8192,171)
    kx=rng.permuted(ix,axis=1)
    r=[]
    for k in keys:
        w=compare_matrix(y,b+s[k].to_numpy()[j],q)
        adj=(w-t.wins[0])[mask].sum()/t.den[mask].sum()
        g=Table(t.days,np.stack([t.wins[0],w]),t.den)
        for v in [ix,kx[:,:5],kx[:,5:]]:
            a=subset_auc(g,v)
            delta=a[:,1]-a[:,0]
            r.append(dict(key=k,count=v.shape[1],matched_pairs=int(mask.sum()/2),matched_delta=adj,mean=delta.mean(),median=np.median(delta),
                win=np.mean(delta>0),loss01=np.mean(delta<-.01),q05=np.quantile(delta,.05),q95=np.quantile(delta,.95),high_base=np.mean(delta[a[:,0]>=.65])))
    z=pd.DataFrame(r)
    z.to_csv(ROOT/'small.csv',index=False)
    print(z.round(6).to_string(index=False),flush=True)
def run():
    f=factors()
    matches(f)
    z=scan(f,conditional)
    old=read('Results/V167/folds.csv')
    for k in ['tail','mixed']:
        np.testing.assert_allclose(z.loc['original.'+k,:'offset'].to_numpy(float),old.loc['equal.'+k,:'offset'].to_numpy(float),atol=1.e-12,rtol=0)
    z.to_csv(ROOT/'folds.csv')
    print(z.round(6).to_string(),flush=True)
    keys=list(dict.fromkeys(['original.mixed','distance.mixed','both.mixed','mirror.mixed',*z.index[z.ok]]))
    v=diagnostics(f,keys,ROOT,conditional)
    v.to_csv(ROOT/'stress.csv')
    print(v.round(6).to_string(),flush=True)
    check(f,keys)
if __name__=='__main__':
    with threadpool_limits(1):run()

