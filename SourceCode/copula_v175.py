"""Predefined daily moments. No Test data, no labels in features."""
from manual_v174 import rank,stat,Path,np,pd,roc_auc_score
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
D=Path('Results/V175')
COLS=['date_enc','feature011','feature012','feature013','up_lag0','up_lag1']
def corr(x,y):return np.corrcoef(x,y)[0,1]
def feature(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    r,t=[2*rank(g[k]) for k in ['feature013','feature011']]
    x=r*r
    top=(t+1)/2;low=(1-t)/2
    b=g.up_lag0.to_numpy()
    a=dict(S=-corr(x,t),abs=-corr(abs(r),t),four=-corr(x*x,t),normal=-corr(ndtri(.5+r/2)**2,t),
        edge=-corr((abs(r)>.8)*1.,t),active=-corr(x,top**3),quiet=corr(x,low**3),
        logactive=corr(x,np.log(low)),logquiet=-corr(x,np.log(top)),
        turnbow=corr(x,t*t),turn3=corr(x,5*t**3-3*t),body=-corr(x,np.sign(t)),
        sign=corr(r,t),signed2=corr(r*abs(r),t),signed3=corr(5*r**3-3*r,t),
        signedbow=corr(r,t*t),tails=t[r>.8].mean()-t[r<-.8].mean(),breadth=b[b>=0].mean(),
        left=-corr(np.minimum(r,0)**2,t),right=-corr(np.maximum(r,0)**2,t))
    cap=(5*(rank(g.feature012)+.5)).astype(int)
    lag=g.up_lag1.to_numpy()
    for name,key in [('size',cap),('lag',lag),('both',3*cap+lag+1)]:
        q=pd.DataFrame(dict(r=r,t=t)).groupby(key).rank(pct=True).to_numpy()-.5
        a[name]=-corr(q[:,0]**2,q[:,1])
    valid=(g.feature011.to_numpy()!=0)&(g.feature013.to_numpy()!=0)&(b>=0)
    a['valid']=-corr(rank(r[valid])**2,rank(t[valid]))
    a['drift']=corr(abs(r),abs(t))
    return a
def make():
    a=[];l=[]
    for split in ['Train','Validation']:
        data=pd.read_parquet(split+'.parquet',columns=COLS+['label'])
        for i,g in data.groupby('date_enc'):
            a.append(dict(d=i,**feature(g[COLS])))
            l.append(dict(d=i,p=g.label.sum(),n=len(g)))
    df=pd.DataFrame(a).set_index('d')
    np.testing.assert_allclose(df.S,-pd.read_csv('Results/V174/history.csv').S,atol=1e-13,rtol=0)
    assert df.index.tolist()==list(range(275)) and np.isfinite(df).all().all()
    df.to_csv(D/'signals.csv');pd.DataFrame(l).set_index('d').to_csv(D/'evaluation.csv')
def load():
    return [pd.read_csv(D/(s+'.csv'),index_col=0,float_precision='round_trip') for s in ('signals','evaluation')]
def metrics(df,l):
    p,n=l.to_numpy(float).T; y=p/n
    i,j=np.triu_indices(len(y),1)
    pos=p[i]*(n[j]-p[j]);neg=p[j]*(n[i]-p[i])
    w=pos+neg
    x=df.to_numpy()
    gain=.5*(pos-neg)[:,None]*np.sign(x[i]-x[j])
    def auc(a,b):
        sel=(i>=a)&(j<b)
        return .5+gain[sel].sum(0)/(p[a:b].sum()*(n-p)[a:b].sum())
    def pair(mask):return .5+gain[mask].sum(0)/w[mask].sum()
    r={f'w{a}':auc(a,b) for a,b in [(90,120),(125,180),(190,250)]}
    for a in [75,100,125,150,175,200]:r['f'+str(a)]=auc(a,a+50)
    r['last75']=auc(175,250)
    r['val']=auc(250,275)
    r['cross']=pair((i>=50)&(i<250)&(j>=250))
    r['farTr']=pair((i>=50)&(j<250)&(j-i>=12))
    r['far']=pair((i>=50)&(j-i>=12))
    r['long']=pair((i>=50)&(j-i>=100))
    for a,b,k in [(50,250,'Tr'),(250,275,'Va')]:
        u=(np.arange(len(y))>=a)&(np.arange(len(y))<b)&((y<=.2)|(y>=.8))
        r['ext'+k]=np.array([roc_auc_score(y[u]>=.8,v[u]) for v in x.T])
    r['shift']=(x[250:].mean(0)-x[:250].mean(0))/x[:250].std(0)
    r['valHigher']=(np.sign(x[250:,None]-x[None,50:250]).mean((0,1))+1)*.5
    stats=pd.DataFrame(r,index=df.columns)
    stats['main']=stats[['f100','f150','f200']].mean(axis=1)
    stats['hand']=stats[['w90','w125','w190']].mean(axis=1)
    stats['off']=stats[['f75','f125','f175']].mean(axis=1)
    return stats
def run():
    make();x,l=load()
    a=metrics(x,l)
    a.to_csv(D/'scores.csv')
    print(a[['hand','main','off','farTr','far','cross','val','extTr','extVa','shift']].round(4).to_string())
    for v in [l[50:250],l[250:]]:
        y=v.p/v.n;print('down, up',sum(y<=.2),sum(y>=.8))
if __name__=='__main__':
    with threadpool_limits(1):run()
