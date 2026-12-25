"""Incremental AUC of ranking only stocks on the same date."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from design_v129 import draw
from threadpoolctl import threadpool_limits
D=Path('Results/V188')
def run():
    rows=[];summary=[];draws=[]
    s=pd.read_csv('Results/V187/daily.csv',index_col=0,float_precision='round_trip')
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']:
        with np.load('outputs/v21/'+tag+'.npz') as f:
            d,y,b=[f[k] for k in ('date','label','V19')]
        if tag=='frozen':
            u=d>=175;d,y,b=d[u],y[u],b[u]
        days,j,n=np.unique(d,return_inverse=True,return_counts=True)
        assert np.all(np.diff(d)>=0)
        q=np.r_[0,n.cumsum()]
        g=[];p=[];v=[];ranks=np.empty(len(y))
        for a,c,i in zip(q,q[1:],days):
            vp=y[a:c].sum();z=roc_auc_score(y[a:c],b[a:c])
            hit=(z-.5)*vp*(c-a-vp)
            p.append(vp);g.append(hit);v.append(z)
            ranks[a:c]=(rankdata(b[a:c])-.5)/(c-a)-.5
            rows.append(dict(tag=tag,day=i,pos=vp,size=c-a,daily=z,extra=hit))
        p=np.array(p,float);g=np.array(g);v=np.array(v)
        den=p.sum()*(n-p).sum()
        inc=g.sum()/den
        out=dict(tag=tag,daily=v.mean(),weighted=.5+g.sum()/(p@(n-p)),win=(v>.5).mean(),gain=inc,
            max_gain=.5*(p@(n-p))/den,worst_day=v.min(),worst_drop=np.min((g.sum()-g)/((p.sum()-p)*((n-p).sum()-n+p))))
        for k in ['V174','thin90']:
            base=s[k].loc[d].to_numpy()
            mix=base+1e-7*ranks
            diff=roc_auc_score(y,mix)-roc_auc_score(y,base)
            assert abs(diff-inc)<1e-11,(diff,inc)
            out[k]=roc_auc_score(y,mix)
        summary.append(out)
        if tag!='early':continue
        for end in [250,275]:
            for count in [5,13,18]:
                for gap in [1,12]:
                    if (count-1)*gap>=end-50:continue
                    ix=draw(np.ones(end-50),count,4096,188+end+count+gap,g=gap)
                    delta=g[ix].sum(1)/(p[ix].sum(1)*(n-p)[ix].sum(1))
                    draws.append(dict(end=end-1,days=count,gap=gap,mean=delta.mean(),win=(delta>0).mean(),q05=np.quantile(delta,.05),
                            q95=np.quantile(delta,.95),p700=(delta>=.00756).mean(),p706=(delta>=.01356).mean()))
    pd.DataFrame(rows).to_csv(D/'within.csv',index=False)
    for name,data in [('summary',summary),('draws',draws)]:
        frame=pd.DataFrame(data);frame.to_csv(D/(name+'.csv'),index=False)
        print(frame.round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
