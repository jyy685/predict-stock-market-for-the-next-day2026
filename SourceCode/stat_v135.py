"""Train-only discovery of single market statistics. No Test reads."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
OUT=Path('Results/V135')
RAW=[f'feature{i:03d}' for i in [1,2,3,7,8,9,10,11,12,13,14]]
LAG=['up_lag'+str(i) for i in range(5)]
CALC=['v_ret','v_gap','v_intra','v_range','v_bounce','v_pullback']
KEY=['date_enc','Stk_enc','sample_id']
FIXED={'raw.f013.iqr':1,'raw.f011.iqr':1,'raw.f014.sd':1,
       'price.ret.medabs':1,'net.mean4':1,'breadth.lag0':1,'breadth.reverse':1}

def stats(x):
    _,count=np.unique(x,return_counts=True)
    p=count/len(x)
    a,b,c,d,e,f,g,h,i,j,k=np.quantile(x,[.01,.05,.10,.20,.25,.5,.75,.8,.90,.95,.99])
    u=x.mean()
    sd=x.std(ddof=1)
    z=(x-u)/max(sd,1.e-12)
    width=g-e
    y=abs(x)
    return dict(mean=u,sd=sd,minimum=x.min(),maximum=x.max(),median=f,iqr=width,
      i60=h-d,i80=i-c,i90=j-b,i98=k-a,range=x.max()-x.min(),q01=a,q05=b,q10=c,q25=e,q75=g,q90=i,q95=j,q99=k,
      mad=np.median(abs(x-f)),medabs=np.median(y),meanabs=y.mean(),avgdev=abs(x-u).mean(),
      skew=(z**3).mean(),kurt=(z**4).mean(),bowley=(g+e-2*f)/max(width,1e-10),
      asym=(i+c-2*f)/max(i-c,1e-10),tail=width/max(j-b,1.e-10),
      near=(y<.1).mean(),mid=(y<.5).mean(),inside=(y<1).mean(),ext=(y>=2).mean(),
      very=(y>=3).mean(),left=(x < -1).mean(),right=(x>1).mean(),positive=(x>0).mean(),
      nuniq=len(count)/len(x),mode_mass=p.max(),entropy=-p@np.log(p),hhi=p@p,
      top5=np.sort(p)[-5:].sum(),trim=np.clip(x,b,j).mean(),tailsign=(x>2).mean()-(x< -2).mean(),
      abs90=np.quantile(y,.9),abs99=np.quantile(y,.99))
def snapshot(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    d={}
    def add(key,x):
        d.update({key+'.'+k:v for k,v in stats(x).items()})
    for name in RAW:
        x=g[name].to_numpy(float)
        k='f'+name[-3:]
        add('raw.'+k,x)
        add('nz.'+k,x[x!=0])
        d['raw.'+k+'.zero']=(x==0).mean()
    mask=g.v_missing.eq(0)&g.feature011.ne(0)&g.feature012.ne(0)
    for name in CALC:add('price.'+name[2:],g.loc[mask,name].to_numpy(float))
    flags=g[LAG].to_numpy(float)
    p=(flags==1).sum(0)/(flags>=0).sum(0)
    for i,a in enumerate(p):d[f'breadth.lag{i}']=a
    d.update({'breadth.reverse':-p[0],'breadth.mean':p.mean(),'breadth.std':p.std(),
        'breadth.range':np.ptp(p),'breadth.slope':p@np.array([2,1,0,-1,-2])/10,
        'breadth.median':np.median(p),'breadth.accel':p[0]-p[1],'breadth.surprise':p[0]-p[1:].mean(),
        'breadth.entropy':-p[0]*np.log(p[0])-(1-p[0])*np.log(1-p[0])})
    ok=(flags>=0).all(1)
    v=flags[ok]
    for i in range(6):d['streak.count'+str(i)]=(v.sum(1)==i).mean()
    for i in range(1,5):
        d['streak.same'+str(i)]=(v[:,0]==v[:,i]).mean()
        d['streak.flip'+str(i)]=np.mean(v[:,0]!=v[:,i])
        d['streak.bothup'+str(i)]=np.mean((v[:,0]+v[:,i])==2)
        d['streak.bothdown'+str(i)]=np.mean((v[:,0]+v[:,i])==0)
    d['streak.ratesd']=v.mean(1).std()
    d['streak.switch']=np.mean(v[:,1:]!=v[:,:-1])
    fields=RAW+CALC+LAG
    a=g.loc[mask&ok,fields].to_numpy(float)
    short=[s.replace('feature','f').replace('up_lag','lag') for s in fields]
    for typ,u in [('pearson',a),('spearman',rankdata(a,axis=0))]:
        with np.errstate(invalid='ignore',divide='ignore'):c=np.corrcoef(u.T)
        for i,j in zip(*np.triu_indices(len(fields),1)):
            d[typ+'.'+short[i]+'_'+short[j]]=c[i,j]
    return d

def read(split):
    assert split in ['Train','Validation']
    raw=pd.read_parquet(split+'.parquet',columns=KEY+RAW+LAG).sort_values(KEY[:2]).reset_index(drop=True)
    f=pd.read_parquet('outputs/v14/'+split+'_features.parquet',columns=KEY+CALC+['v_missing']).reset_index(drop=True)
    for k in KEY:np.testing.assert_array_equal(f[k],raw[k])
    return pd.concat([raw,f.drop(columns=KEY)],axis=1)
def make(split):
    x=read(split)
    f=pd.DataFrame([dict(date_enc=t,**snapshot(g)) for t,g in x.groupby('date_enc')]).set_index('date_enc')
    prefix='V109' if split=='Train' else 'V115'
    net=pd.read_csv('Results/'+prefix+'/features.csv',index_col=0)
    net=net.rename(columns=lambda a:('net.' if a.startswith(('industry','analyst','shareholder','mean4','one')) else 'state.')+a)
    f=f.join(net)
    assert f.index.equals(net.index)
    f.to_csv(OUT/(split+'.csv'))
    return f
def labels(split):
    assert split in ('Train','Validation')
    return pd.read_parquet(split+'.parquet',columns=['date_enc','label']).groupby('date_enc').label.agg(['sum','size'])
def auc(x,p,n):
    if x.ndim==1:x=x[:,None]
    order=np.argsort(x,axis=0,kind='stable')
    vals=np.take_along_axis(x,order,axis=0)
    w=(n-p)[order]
    starts=np.vstack([np.ones((1,x.shape[1]),bool),vals[1:]!=vals[:-1]])
    finishes=np.vstack([starts[1:],np.ones((1,x.shape[1]),bool)])
    cw=w.cumsum(0)
    before=np.maximum.accumulate(np.where(starts,cw-w,0),axis=0)
    after=np.minimum.accumulate(np.where(finishes,cw,np.inf)[::-1],axis=0)[::-1]
    return ((before+after)*p[order]).sum(0)/(2*p.sum()*(n-p).sum())

def group(k):
    a,b=k.split('.')[:2]
    if a in ('raw','nz','price'):return a+'.'+b
    if a=='net':return a+'.'+b.split('_')[0] if '_' in b else a+'.sync'
    return a
def run():
    f=pd.read_csv(OUT/'Train.csv',index_col=0,float_precision='round_trip') if (OUT/'Train.csv').exists() else make('Train')
    f=f.loc[:,np.isfinite(f).all()&(f.iloc[:99].nunique()>=5)]
    truth=labels('Train')
    p,n=truth.to_numpy(float).T
    np.testing.assert_array_equal(f.index,truth.index)
    x=f.to_numpy(float)
    def score(a,b):return auc(x[a:b],p[a:b],n[a:b])
    t=pd.DataFrame({'field':f.columns,'family':[group(k) for k in f.columns],
         'fit':score(0,99),'second':score(100,174),'last':score(175,250),
         'all':score(0,250),'later':score(100,250),
         **{'fold'+str(i):score(i,i+50) for i in (100,150,200)}})
    t['sign']=np.where(t.fit>=.5,1,-1)
    t['start']=abs(t.fit-.5)
    t['stability']=np.minimum(t.start,(t.second-.5)*t.sign)
    t['forward']=.5+t.sign*(t['last']-.5)
    t['foldmean']=.5+t.sign*(t[['fold100','fold150','fold200']].mean(axis=1)-.5)
    t['eligible']=~t.field.str.contains(r'^(?:raw|nz)\.f0(?:07|08|09|10|12)\.|^(?:raw|nz)\..*\.(?:mean|sd|zero)$|^state\.n_valid$|^.*\.f0(?:07|08|09|10|12)_')
    # Exclude near-constant values distorted by rounding.
    t['eligible']&=np.ptp(x[:99],axis=0)>1.e-6
    s=t[t.eligible]
    picks=[]
    for mode in ('start','stability'):
        z=s.sort_values(mode,ascending=False).drop_duplicates('family')
        if mode=='stability':z=z[z.stability>0]
        picks.extend([(mode,row.field,row.sign) for row in z.itertuples()])
    picks.extend([('fixed',k,v) for k,v in FIXED.items()])
    lock=pd.DataFrame(picks,columns=['type','field','sign'])
    lock.to_csv(OUT/'locked.csv',index=False)
    t.to_csv(OUT/'search.csv',index=False)
    for what in ['stability','foldmean','all']:
        z=t.assign(ext=abs(t['all']-.5)).sort_values('ext' if what=='all' else what,ascending=False)
        print(what,z[['field','fit','second','last','foldmean','all','eligible']].head(9).round(5).to_string(index=False))
    print(len(f.columns),len(lock),len(s))
if __name__=='__main__':
    with threadpool_limits(1):run()


