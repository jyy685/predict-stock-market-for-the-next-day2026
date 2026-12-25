"""Diagnostics for the chosen width k=2. No further coefficient search."""
from width_v190 import D,pd,np,rank,draw,compare_matrix,threadpool_limits,roc_auc_score
def run():
    s=pd.read_csv('Results/V187/daily.csv',index_col=0,float_precision='round_trip')
    with np.load('outputs/v21/early.npz') as f:d,y,v=[f[t] for t in ('date','label','V19')]
    days,j,n=np.unique(d,return_inverse=True,return_counts=True)
    m=np.r_[0,n.cumsum()]
    p=np.add.reduceat(y,m[:-1]).astype(float);den=p[:,None]*(n-p)[None,:]
    r=pd.Series(v).groupby(d).rank().to_numpy()
    u=(r-.5)/n[j]-.5
    base=s.V174.loc[d].to_numpy()
    w0=compare_matrix(y,base+1.e-7*u,m)
    w1=compare_matrix(y,base+2*u/np.sqrt(n[j]-1),m)
    assert np.all(w0.diagonal()==w1.diagonal())
    delta=w1-w0
    far=abs(days[:,None]-days[None,:])>=12
    z=[];b=[];parts=[]
    for end in [250,275]:
        k=days<end
        mask=far&k[:,None]&k[None,:]
        def gain(h):return delta[h].sum()/den[h].sum()
        rng=np.random.default_rng(190)
        for start in range(50,end,25):
            q=(days<start)|(days>=start+25)
            parts.append(dict(end=end-1,omit=start,gain=gain(mask&q[:,None]&q[None,:])))
        for size in [5,25]:
            count=(end-50)//size
            a=rng.multinomial(count,np.ones(count)/count,4096).repeat(size,axis=1)
            a=np.pad(a,((0,0),(0,275-end)))
            def total(mat):return ((a@(mat*mask))*a).sum(1)
            t=total(delta)/total(den)
            b.append(dict(end=end-1,group=size,win=(t>0).mean(),p05=np.quantile(t,.05),p95=np.quantile(t,.95)))
        for length in (5,13,18):
            for gap in (1,12):
                if (length-1)*gap>=end-50:continue
                ix=draw(np.ones(end-50),length,16384,1190+length*7+gap+end,g=gap)
                def select(w):return w[ix[:,:,None],ix[:,None,:]].sum((1,2))
                a=select(w0)/select(den)
                t=select(delta)/select(den)
                for name,sel in dict(all=np.ones(len(a),bool),strong=a>=.65).items():
                    z.append(dict(end=end-1,length=length,gap=gap,subset=name,n=sel.sum(),mean=t[sel].mean(),
                                win=(t[sel]>0).mean(),p05=np.quantile(t[sel],.05),p95=np.quantile(t[sel],.95),over_gap=(t[sel]>=.0045).mean()))
    for k,i in [('blocks',parts),('bootstrap',b),('stress',z)]:
        df=pd.DataFrame(i);df.to_csv(D/(k+'.csv'),index=False)
        print(df.round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
