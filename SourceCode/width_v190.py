"""Evaluate exact paired effects of finite within-day rank width."""
from manual_v174 import pd,np,rank,Path,roc_auc_score
from design_v129 import draw
from market_evaluation import compare_matrix
from threadpoolctl import threadpool_limits
D=Path('Results/V190')
def run():
    x=pd.read_csv('Results/V187/daily.csv',index_col=0,float_precision='round_trip').V174
    ref=pd.read_csv('Results/V188/summary.csv',index_col=0)
    rows=[];stress=[];pairs=[]
    for tag in ref.index:
        with np.load('outputs/v21/'+tag+'.npz') as f:
            d,y,v=[f[k] for k in ('date','label','V19')]
        if tag=='frozen':
            keep=d>=175;d,y,v=d[keep],y[keep],v[keep]
        days,j,n=np.unique(d,return_inverse=True,return_counts=True)
        b=np.r_[0,n.cumsum()]
        p=np.add.reduceat(y,b[:-1]).astype(float);den=p[:,None]*(n-p)[None,:]
        r=np.concatenate([rank(v[lo:hi]) for lo,hi in zip(b,b[1:])])
        base=x.loc[d].to_numpy()
        ref_score=base+1.e-7*r
        auc=roc_auc_score(y,ref_score)
        assert abs(auc-ref.at[tag,'V174'])<1e-11
        if tag=='early':
            wins=compare_matrix(y,ref_score,b)
            assert abs(wins.sum()/den.sum()-auc)<1e-12
        for k in [.5,1.,2.]:
            z=base+k*r/np.sqrt(n[j]-1)
            a=roc_auc_score(y,z)
            rows.append(dict(tag=tag,k=k,ref=auc,auc=a,gain=a-auc))
            if tag!='early':continue
            mat=compare_matrix(y,z,b)-wins
            assert np.all(mat.diagonal()==0) and abs(mat.sum()/den.sum()-(a-auc))<1e-12
            cross=(days[:,None]>=250)!=(days[None,:]>=250)
            far=abs(days[:,None]-days[None,:])>=12
            for name,u in dict(cross=cross,far=far,train=far&(days[:,None]<250)&(days[None,:]<250)).items():
                pairs.append(dict(k=k,mask=name,gain=mat[u].sum()/den[u].sum()))
            for end in [250,275]:
                for nd in [5,13,18]:
                    for gap in [1,12]:
                        if (nd-1)*gap>=end-50:continue
                        ix=draw(np.ones(end-50),nd,4096,190+nd+end+gap,g=gap)
                        def select(u):return u[ix[:,:,None],ix[:,None,:]].sum((1,2))
                        ds=select(mat)/select(den)
                        stress.append(dict(k=k,end=end-1,days=nd,gap=gap,gain=ds.mean(),win=(ds>0).mean(),tie=(ds==0).mean(),
                            p05=np.quantile(ds,.05),p95=np.quantile(ds,.95),over_gap=(ds>=.00450).mean()))
    for f,z in [('windows',rows),('pairs',pairs),('draws',stress)]:pd.DataFrame(z).to_csv(D/(f+'.csv'),index=False)
    print(pd.DataFrame(rows).pivot(index='tag',columns='k',values='gain').round(6))
    print(pd.DataFrame(pairs).round(6))
    print(pd.DataFrame(stress).query('k==1 or (days==5 and end==274)').round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
