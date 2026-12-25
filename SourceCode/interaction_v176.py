"""History-only exploratory interactions and validation of the simple 2*b*z rule."""
from copula_v175 import *
from geometry_v130 import plan,context,SCENES
from verify_v136 import daily_draw
from scipy.stats import rankdata
OUT=Path('Results/V176')
def explore(x):
    u=x.S;c=x.sign;v=x.signed3;w=x.signedbow;b=x.breadth-.5
    q=dict(S=u,br=b-c,brw=b+w,sk=-v-.4*c,w=-w-.4*c,odd=-v-w,cb=b*c,absolute=abs(c),sq=c*c,bsq=b*b,
           lift=u-c*c,weak=u-abs(c),trend=u+b-c,adj=u+.5*(b-c),odd1=u-v-.4*c,odd2=u-w-.4*c,
           bow=u-w,skew=u-v,lag=u+.5*(b-c)-c*c,shape=u-x.turnbow,adjust=u+.5*b-c*.5+v,signed3=-v)
    z=(u-u.iloc[:50].mean())/u.iloc[:50].std()
    for k,a in dict(c=c,skew=-v,breadth=b,bow=-w,odd=-w-v).items():
        for h,g in dict(center=np.tanh(z),hi=np.tanh(z-1),flip=np.tanh(abs(c)*5-1),odd=z.clip(-2,2)/2,lin=z/2,gate=(z>2)*1.).items():
            q[k+h]=u+.05*a/a.iloc[:50].std()*g
    b=2*b
    for k in ['S','logactive','abs','active','logquiet']:
        u=x[k];z=(u-u.iloc[:49].mean())/u.iloc[:49].std()
        for tag,v in dict(mul=z*(1+b),smooth=z+2*b*np.tanh(z),soft=z+2*b*z/np.sqrt(1+z*z),direct=b+z,pure=z*b,asinh=np.arcsinh(z)+b*np.tanh(z)).items():
            q[k+tag]=v
    return pd.DataFrame(q)
def scores(x,n):
    assert n<=250
    b=x.breadth; u=x.S
    a=u.iloc[:n];z=(u-a.mean())/a.std()
    q=dict(V174=z,mul=z*2*b,add=z+2*b-1,inter=z*(2*b-1),breadth=b,
           half=z*(.5+b),sqrt=z*np.sqrt(2*b),median=(u-a.median())*2*b,soft=z+2*(2*b-1)*z/np.sqrt(1+z*z),
           bow=z+2*(2*b-1)*np.tanh(z),sign=z*x.sign,minus=z*2*(1-b))
    for k in ['abs','active','logactive','logquiet']:
        q[k]=(x[k]-x[k].iloc[:n].mean())*2*b
    return pd.DataFrame(q)
def auc(z,l):
    p,n=l.to_numpy(float).T
    m=z.to_numpy()
    return (.5+((np.sign(m[:,None,:]-m[None,:,:])*p[:,None,None]*(n-p)[None,:,None]).sum((0,1))*.5)/(p.sum()*(n-p).sum()))
def rolling(x,l):
    folds={}
    for name,n,a,b in [('w90',85,90,120),('w125',120,125,180),('w190',180,190,250),
        *[(f'f{i}',i-1,i,i+50) for i in [75,100,125,150,175,200]],('late',99,175,250),('val',249,250,275),('manualVal',250,250,275)]:
        s=scores(x,n)
        folds[name]=auc(s.iloc[a:b],l.iloc[a:b])
    df=pd.DataFrame(folds,index=s.columns)
    r=df[['f100','f150','f200']]
    v=r-r.loc['V174']
    df['main']=r.mean(axis=1)
    df['hand']=df[['w90','w125','w190']].mean(axis=1)
    df['offset']=df[['f75','f125','f175']].mean(axis=1)
    df['dropGain']=(v.sum(axis=1)-v.max(axis=1))/2
    df.to_csv(OUT/'rolling.csv')
    print(df[['f100','f150','f200','main','hand','offset','late','val','manualVal','dropGain']].round(5).to_string())
def stress(x,l):
    s=scores(x,49)
    m=metrics(s,l);m.to_csv(OUT/'pairs.csv')
    y=(l.p/l.n).to_numpy();p,n=l.to_numpy(float).T
    i,j=np.triu_indices(len(y),1)
    keep=(i>=50)&(j-i>=12)
    den=p[i]*(n[j]-p[j])+p[j]*(n[i]-p[i])
    delta=np.sign(s.to_numpy()[i]-s.to_numpy()[j])
    diff=(delta-delta[:,[0]])*(.5*(p[i]*n[j]-p[j]*n[i]))[:,None]
    def gain(ok):return diff[ok].sum(0)/den[ok].sum()
    r={}
    for k in range(50,275,25):
        idx=keep&((i<k)|(i>=k+25))&((j<k)|(j>=k+25))
        r['omit'+str(k)]=gain(idx)
        if k<250:r['train'+str(k)]=gain(idx&(j<250))
    for k in [0,12,50,100]:
        r['gap'+str(k)]=gain((i>=50)&(j-i>=k))
    for k,v in [('all',keep),('train',keep&(j<250))]:
        b=x.breadth.to_numpy()
        r[k+'Matched']=gain(v&(abs(b[i]-b[j])<.05))
        r[k+'Mixed']=gain(v&(abs(b[i]-.5)<.3)&(abs(b[j]-.5)<.3))
    drop=pd.DataFrame(r,index=s.columns)
    drop.to_csv(OUT/'blocks.csv')
    m['worst']=drop.filter(regex='omit').min(axis=1);m['worstTr']=drop.filter(regex='train[0-9]').min(axis=1)
    print(m[['farTr','cross','far','long','extTr','extVa','shift','valHigher','worst','worstTr']].round(5).to_string(),flush=True)
    draws=[]
    for k in [5,13,18]:
        for scene in SCENES:
            ix=plan(np.arange(50,275),context(),scene,k,seed=3217)+50
            v=daily_draw(s.to_numpy(),p,n,ix)
            t=v-v[:,[0]]
            for name,a,z in zip(s.columns,v.T,t.T):
                draws.append(dict(candidate=name,k=k,scene=scene,mean=a.mean(),gain=z.mean(),win=(z>0).mean(),tie=(z==0).mean(),q05=np.quantile(z,.05),q95=np.quantile(z,.95)))
    v=pd.DataFrame(draws)
    v.to_csv(OUT/'draws.csv',index=False)
    print(v[v.candidate=='mul'].round(5).to_string(index=False))
def direction(x,l):
    y=l.p/l.n
    rows=[]
    for a,b,n in [(50,250,49),(250,275,249),(250,275,250)]:
        f=scores(x,n)
        h=y.iloc[a:b];h=h[(h<=.2)|(h>=.8)]
        g=f.loc[h.index]
        for k,v in g.items():
            def extreme(d):
                r=v.drop(index=d);return roc_auc_score(h.loc[r.index]>=.8,r)
            alt=[extreme(d)-roc_auc_score(h.drop(d)>=.8,g.V174.drop(d)) for d in h.index]
            up=v[h>=.8].to_numpy();dn=v[h<=.2].to_numpy()
            rows.append(dict(ref=n,signal=k,up=len(up),down=len(dn),correct=(up[:,None]>dn).sum(),pairs=len(up)*len(dn),
                extreme=roc_auc_score(h>=.8,v),worstOmit=min(alt),bestOmit=max(alt)))
    w=pd.DataFrame(rows);w.to_csv(OUT/'direction.csv',index=False)
    print(w[w.signal.isin(['V174','mul','breadth','abs'])].round(5).to_string(index=False))
def run():
    x,l=load()
    a=explore(x)
    metrics(a,l).to_csv(OUT/'exploratory.csv')
    rolling(x,l);stress(x,l);direction(x,l)
if __name__=='__main__':
    with threadpool_limits(1):run()
