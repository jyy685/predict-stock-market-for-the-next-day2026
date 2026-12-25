"""Paired historical audit. Models fixed before stress. No Test access."""
from copula_v175 import load,metrics,Path,np,pd,threadpool_limits,roc_auc_score
from scipy.stats import ks_2samp
from design_v129 import draw
from verify_v136 import daily_draw
D=Path('Results/V183')
def inputs():
    _,l=load()
    x=pd.read_csv('Results/V181/signals.csv',index_col=0,float_precision='round_trip')
    q=pd.read_csv('Results/V182/daily.csv',index_col=0,float_precision='round_trip')
    s=x[['V174','daily','anchor','all','high','flat_mode']].join(q[['two_fields','continuous_high_down']])
    s.insert(1,'V177',(x.V174-x.V174.iloc[:49].mean())*(1+x.daily))
    assert s.index.equals(l.index) and np.isfinite(s).all().all()
    return s,l
def distribution(s,l):
    p,n=l.to_numpy(float).T;y=p/n
    z=s.to_numpy()
    rows=[]
    for start in [100,125,150,175,200,225,250]:
        a=np.arange(50,start);b=np.arange(start,start+25)
        true=(np.sign(y[b,None]-y[a][None,:]).mean()+1)*.5
        for name,v in s.items():
            x=v.to_numpy();order=np.sign(x[b,None]-x[a][None,:])
            predicted=(order.mean()+1)/2
            p1=p[b,None]*(n-p)[a][None,:];p2=p[a][None,:]*(n-p)[b,None]
            cross=.5+.5*((p1-p2)*order).sum()/(p1+p2).sum()
            rows.append(dict(start=start,key=name,actual=true,higher=predicted,bias=predicted-true,ks=ks_2samp(x[a],x[b],method='asymp').statistic,
                shift=(x[b].mean()-x[a].mean())/x[a].std(),ratio=x[b].std()/x[a].std(),cross=cross))
    f=pd.DataFrame(rows);f.to_csv(D/'drift.csv',index=False)
    print(f[f.start==250].round(4).to_string(index=False))
    print(f[f.start<250].assign(mae=lambda v:abs(v.bias)).groupby('key')[['mae','ks','cross']].mean().round(4).to_string())
def direction(s,l):
    y=(l.p/l.n).to_numpy();rows=[];early=[];idx=np.arange(len(y))
    for start,end in [(50,150),(150,250),(50,250),(250,275)]:
        h=(idx>=start)&(idx<end)
        for k,v in s.items():
            x=v.to_numpy()
            ref=x[:49] if start!=250 else x[:249]
            center=np.median(ref);width=np.quantile(abs(ref-center),.8)
            flag=h&(abs(x-center)>=width)
            event=(y>=.8)|(y<=.2)
            early.append(dict(start=start,end=end-1,key=k,events=(h&event).sum(),alerts=flag.sum(),
                hits=(flag&event).sum(),correct=(flag&event&((x>center)==(y>.5))).sum(),
                event_auc=roc_auc_score(event[h],abs(x[h]-center))))
            for t in [.15,.2,.25,.3,.5]:
                u=x[h&(y>=1-t)];d=x[h&(y<t if t==.5 else y<=t)]
                if not len(u)*len(d):continue
                r=(1+np.sign(u[:,None]-d[None,:]))*.5
                rows.append(dict(start=start,end=end-1,tail=t,key=k,ups=len(u),downs=len(d),correct=r.sum(),pairs=r.size,auc=r.mean(),
                    up_hits=(u>center).sum(),down_hits=(d<=center).sum(),balanced=.5*((u>center).mean()+(d<=center).mean())))
    f=pd.DataFrame(rows);f.to_csv(D/'direction.csv',index=False)
    q=pd.DataFrame(early);q.to_csv(D/'alerts.csv',index=False)
    print(f.query('tail==.2 and ((start==50 and end==249) or start==250)').round(4).to_string(index=False))
    print(q.query('(start==50 and end==249) or start==250').round(4).to_string(index=False))
def paired(s,l):
    p,n=l.to_numpy(float).T;y=p/n;v=s.to_numpy();b=s.daily.to_numpy()
    i,j=np.triu_indices(len(v),1)
    w=p[i]*(n[j]-p[j])+p[j]*(n[i]-p[i])
    win=.5*(p[i]*n[j]-p[j]*n[i])[:,None]*np.sign(v[i]-v[j])
    def auc(mask):return .5+win[mask].sum(0)/w[mask].sum() if mask.any() else np.full(v.shape[1],np.nan)
    rows=[];boot=[]
    sign=v[:,0]>v[:49,0].mean()
    follow=(b>0)==(y>.5)
    rng=np.random.default_rng(183)
    for name,mask in [('train',(i>=50)&(j<250)),('cross',(i>=50)&(i<250)&(j>=250)),('val',i>=250),('full',i>=50)]:
        far=mask&(j-i>=12)
        for k,u in dict(all=mask,far=far,matched=mask&(abs(b[j]-b[i])<=.1),
             mixed=mask&(abs(b[i])<.6)&(abs(b[j])<.6),positive=mask&sign[i]&sign[j],
             negative=mask&~sign[i]&~sign[j],follow=mask&follow[i]&follow[j],reverse=mask&~follow[i]&~follow[j]).items():
            rows.append(dict(sample=name,condition=k,pairs=u.sum(),**dict(zip(s,auc(u)))))
        if name not in ['train','full']:continue
        end=250 if name=='train' else 275
        for start in range(50,end,25):
            keep=(np.arange(len(y))<start)|(np.arange(len(y))>=start+25)
            u=far&keep[i]&keep[j];vv=auc(u)
            rows.append(dict(sample=name,condition='drop'+str(start),pairs=u.sum(),**dict(zip(s,vv-vv[0]))))
        for block in [5,25]:
            m=(end-50)//block
            weights=rng.multinomial(m,np.full(m,1/m),size=4096).repeat(block,axis=1)
            weights=np.pad(weights,((0,0),(50,275-end)))
            def total(array):
                mat=np.zeros((len(v),len(v)))
                mat[i[far],j[far]]=array[far]
                return ((weights@mat)*weights).sum(1)
            den=total(w)
            for k,q in zip(s,win.T):
                d=total(q-win[:,0])/den
                boot.append(dict(sample=name,block=block,key=k,q05=np.quantile(d,.05),q95=np.quantile(d,.95),positive=(d>0).mean()))
    f=pd.DataFrame(rows);f.to_csv(D/'pairs.csv',index=False)
    print(f.query("sample in ['train','cross','val'] and condition in ['far','matched','mixed','positive','negative','follow','reverse']").round(4).to_string(index=False))
    a=pd.DataFrame(boot);a.to_csv(D/'bootstrap.csv',index=False)
    print(a.query("block==25").round(4).to_string(index=False))
    r=[]
    for end in [250,275]:
        for count in [5,13,18]:
            for gap in [1,12]:
                if (count-1)*gap>=end-50:continue
                ix=draw(np.ones(end-50),count,4096,183+end+count+gap,g=gap)+50
                q=daily_draw(v,p,n,ix)
                for k,a in zip(s,q.T):
                    d=a-q[:,0]
                    r.append(dict(end=end-1,count=count,gap=gap,key=k,mean=a.mean(),gain=d.mean(),p_win=(d>0).mean(),p_tie=(d==0).mean(),p05=np.quantile(d,.05),p95=np.quantile(d,.95)))
    pd.DataFrame(r).to_csv(D/'draws.csv',index=False)
def run():
    s,l=inputs()
    a=metrics(s,l);a.to_csv(D/'summary.csv');s.to_csv(D/'signals.csv')
    distribution(s,l);direction(s,l);paired(s,l)
if __name__=='__main__':
    with threadpool_limits(1):run()
