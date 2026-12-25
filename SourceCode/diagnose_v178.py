"""Retrospective historical attribution only. No Test or public scores as inputs."""
from copula_v175 import *
from interaction_v176 import scores
OUT=Path('Results/V178')
def run():
    x,l=load()
    p,n=l.to_numpy(float).T;y=p/n;b=x.breadth.to_numpy()
    rows=[];stages=[]
    for ref,start,stop in [(49,50,250),(249,250,275),(49,50,275)]:
        f=scores(x,ref)
        z=f.V174.to_numpy();m=f['mul'].to_numpy()
        i,j=np.triu_indices(len(y),1);keep=(i>=start)&(j<stop)
        if start==50 and stop==275:keep&=(i<250)&(j>=250)
        i,j=i[keep],j[keep]
        w=p[i]*(n[j]-p[j])+p[j]*(n[i]-p[i])
        delta=.5*(np.sign(m[i]-m[j])-np.sign(z[i]-z[j]))*(p[i]*n[j]-p[j]*n[i])
        change=np.sign(m[i]-m[j])!=np.sign(z[i]-z[j])
        den=w.sum() if start==50 and stop==275 else p[start:stop].sum()*(n-p)[start:stop].sum()
        labels=dict(all=np.ones(len(i),bool),positive=(z[i]>0)&(z[j]>0),negative=(z[i]<0)&(z[j]<0),
            opposite=z[i]*z[j]<0,breadthMatched=abs(b[i]-b[j])<=.05,aboveMeanMove=(b[i]-.5)*(b[j]-.5)<0,
            extremeDirection=((y[i]>=.8)&(y[j]<=.2))|((y[j]>=.8)&(y[i]<=.2)))
        assert not change[labels['opposite']].any()
        for k,u in labels.items():
            rows.append(dict(first=start,last=stop-1,ref=ref,segment=k,pairs=u.sum(),changed=change[u].sum(),won=(delta[u]>0).sum(),
                             lost=(delta[u]<0).sum(),contribution=delta[u].sum()/den))
        if start==50 and stop==275:continue
        for k,mask in [('all',np.ones(len(y),bool)),('positive',z>0),('negative',z<0)]:
            u=mask&(np.arange(len(y))>=start)&(np.arange(len(y))<stop)
            stages.append(dict(first=start,last=stop-1,segment=k,days=u.sum(),today_next_corr=np.corrcoef(b[u],y[u])[0,1] if u.sum()>1 else np.nan,
                today_next_same=((b[u]-.5)*(y[u]-.5)>0).mean() if u.sum() else np.nan))
    a=pd.DataFrame(rows);q=pd.DataFrame(stages)
    print(a.round(6).to_string(index=False));print(q.round(5).to_string(index=False))
    a.to_csv(OUT/'attribution.csv',index=False);q.to_csv(OUT/'stages.csv',index=False)
    assert abs(a.loc[(a['first']==250)&(a.segment=='all'),'contribution'].item()-(.764131-.680871))<1e-6
if __name__=='__main__':run()
