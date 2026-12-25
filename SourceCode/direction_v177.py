"""V174 with a single observable interaction. Audit and inference are separate."""
from manual_v174 import *
from scipy.stats import pearsonr
from threadpoolctl import threadpool_limits
OUT=Path('Results/V177')
FIELDS=COLS+['up_lag0']
def snapshot(g):
    assert set(g)==set(FIELDS)
    rows=[]
    for d,u in g.groupby('date_enc'):
        r=(u.feature013.rank()-((len(u)+1)/2)).to_numpy()
        t=u.feature011.rank().to_numpy()
        v=u.up_lag0.to_numpy()
        assert np.isin(v,[-1,0,1]).all()
        b=(v==1).sum()/(v>=0).sum()
        rows.append((d,pearsonr(r*r,t).statistic,b))
    return pd.DataFrame(rows,columns=['d','s','b']).set_index('d')
def score(g,mu,sd):
    return 2*g.b*((mu-g.s)/sd)
def audit():
    a=pd.concat([pd.read_parquet(k+'.parquet',columns=FIELDS+['label']) for k in ['Train','Validation']])
    g=snapshot(a[FIELDS]);v=pd.read_csv('Results/V175/signals.csv')
    assert g.index.tolist()==list(range(275)) and np.isfinite(g).all().all()
    np.testing.assert_allclose(g.s,-v.S,atol=1e-13,rtol=0)
    np.testing.assert_allclose(g.b,v.breadth,atol=1e-13,rtol=0)
    r=pd.read_csv('Results/V176/rolling.csv',index_col=0)
    rows=[]
    for name,n,i,j in [('w90',85,90,120),('w125',120,125,180),('w190',180,190,250),
        *[(f'f{k}',k-1,k,k+50) for k in [75,100,125,150,175,200]],('late',99,175,250),('val',249,250,275),('manualVal',250,250,275)]:
        q=g.s.iloc[:n];z=score(g.iloc[i:j],q.mean(),q.std())
        sample=a[a.date_enc.between(i,j-1)]
        actual=roc_auc_score(sample.label,sample.date_enc.map(expit(z/4)))
        assert abs(actual-r.loc['mul',name])<1e-12
        rows.append(dict(fold=name,endfit=n-1,first=i,last=j-1,base=r.loc['V174',name],auc=actual,gain=actual-r.loc['V174',name]))
    pd.DataFrame(rows).to_csv(OUT/'audit.csv',index=False)
    m=json.loads((D/'freeze.json').read_text('utf8'))['method']
    assert abs(g.s.iloc[:250].mean()-m['mu'])<1e-14 and abs(g.s.iloc[:250].std()-m['sd'])<1e-14
    g.to_csv(OUT/'history.csv');print('Validated',len(rows),'windows')
    return g,a.groupby('date_enc').label.agg(['sum','size']).to_numpy(float).T
def stress(g,labels):
    from design_v129 import draw
    from verify_v136 import daily_draw
    p,n=labels
    out=[]
    for nref,start,stop in [(49,50,275),(49,50,250),(74,75,275),(99,100,275),(149,150,275)]:
        q=g.s.iloc[:nref];z=(q.mean()-g.s)/q.std()
        scores=np.column_stack([z,2*z*g.b])
        for count in [5,13,18]:
            for gap in [1,6,12]:
                if (count-1)*gap+1>stop-start:continue
                ix=draw(np.ones(stop-start),count,4096,177+gap+count+start,g=gap)+start
                v=daily_draw(scores,p,n,ix)
                delta=v[:,1]-v[:,0];high=v[:,0]>=.65
                out.append(dict(ref=nref,first=start,last=stop-1,k=count,gap=gap,base=v[:,0].mean(),delta=delta.mean(),
                    q05=np.quantile(delta,.05),q95=np.quantile(delta,.95),win=(delta>0).mean(),tie=(delta==0).mean(),
                    highN=high.sum(),highDelta=delta[high].mean() if high.sum() else np.nan))
    h=pd.DataFrame(out);h.to_csv(OUT/'pools.csv',index=False)
    print(h.groupby(['first','last','k']).delta.agg(['min','mean','max']).round(5).to_string())
    print(h.iloc[:9].round(5).to_string(index=False))
    q=g.s.iloc[:49];z=((q.mean()-g.s)/q.std()).to_numpy()
    v=z*2*g.b.to_numpy()
    i,j=np.indices((len(p),len(p)))
    use=(i>=50)&(j>=50)&(abs(i-j)>=12)
    den=use*p[:,None]*(n-p)[None,:]
    gain=.5*den*(np.sign(v[:,None]-v[None,:])-np.sign(z[:,None]-z[None,:]))
    rng=np.random.default_rng(177);res=[]
    for stop in [250,275]:
        for block in [5,25]:
            nblock=(stop-50)//block
            weights=rng.multinomial(nblock,np.full(nblock,1/nblock),size=4096).repeat(block,axis=1)
            w=np.pad(weights,((0,0),(50,275-stop)))
            f=lambda a:np.sum((w@a)*w,axis=1)
            d=f(gain)/f(den)
            res.append(dict(last=stop-1,block=block,gain=gain[:stop,:stop].sum()/den[:stop,:stop].sum(),q05=np.quantile(d,.05),q95=np.quantile(d,.95),win=(d>0).mean()))
    pd.DataFrame(res).to_csv(OUT/'resample.csv',index=False);print(pd.DataFrame(res).round(5).to_string(index=False))
def freeze():
    m=json.loads((D/'freeze.json').read_text('utf8'))['method']
    files=[Path(__file__),Path('SourceCode/manual_v174.py'),D/'freeze.json',OUT/'audit.csv',OUT/'protocol.md',OUT/'resample.csv',OUT/'pools.csv',Path('Results/V176/rolling.csv')]
    freeze_files(OUT,'Submission_V177_turnover_breadth.csv',files,dict(mu=m['mu'],sd=m['sd'],model='sigmoid(2*b*(mu-S)/(4*sd))'))
def export():
    policy=check(OUT);m=policy['method']
    g=pd.read_parquet('Test.parquet',columns=FIELDS)
    s=snapshot(g)
    np.testing.assert_allclose(s.s,calc(g),atol=1e-13,rtol=0)
    export_daily(OUT,policy,g,expit(score(s,m['mu'],m['sd'])/4))
if __name__=='__main__':
    with threadpool_limits(1):{'audit':lambda:stress(*audit()),'freeze':freeze,'export':export}[sys.argv[1]]()
