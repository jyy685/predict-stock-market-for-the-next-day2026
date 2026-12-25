"""V215 and V216. Orthogonal within-cell tests and graph-free controls."""
from extremes_v197 import np,pd,Path,threadpool_limits,Study,setup,tags,summarize
from credit_v201 import pct
from stress_v202 import stress
from dictionary_v208 import C,LAYERS
from scipy.stats import rankdata
P=Path('Results/V215');D=Path('Results/V216')
def compute():
    cols=['date_enc','feature013','feature011']+[layer+'_'+suffix for layer in LAYERS for suffix in ['gap_turn','peer_turn','peer_up','peer_prev']]
    f=pd.read_parquet(C/'features.parquet',columns=cols)
    rows=[]
    for i,g in f.groupby('date_enc'):
        r,t=g[cols[1:3]].to_numpy(float).T
        n=len(g)
        def bin10(z):return (2*rankdata(z)-1).astype(int)*10//(2*n)
        z=bin10(r)*10+bin10(t)
        w=1/g.groupby('feature013').feature013.transform('size').to_numpy()
        e=w-(np.bincount(z,weights=w)/np.maximum(np.bincount(z),1))[z]
        assert abs(np.bincount(z,weights=e)).max()<1e-9
        def cov(y):return (y@e)/n
        gap=[cov(g[l+'_gap_turn'].values) for l in LAYERS]
        peer=[cov(-g[l+'_peer_turn'].values) for l in LAYERS]
        change=[cov((g[l+'_peer_up']-g[l+'_peer_prev']).values) for l in LAYERS]
        rows.append(dict(day=i,joint=np.mean(gap),peer=np.mean(peer),change=np.mean(change),**dict(zip(LAYERS,gap))))
    a=pd.DataFrame(rows).set_index('day');a.to_csv(P/'raw.csv')
    net=a.apply(pct)
    f=pd.read_csv('Results/V203/percentile.csv',index_col=0,float_precision='round_trip')
    x=-pct(pd.read_csv('Results/V191/raw.csv',index_col=0,float_precision='round_trip').x)
    h=f.bin20;c=f.smooth
    own=pd.DataFrame(dict(weaker_X=x,hard=h,smooth=c,hard_X=(x+h)/2,smooth_X=(x+c)/2,replace=(c-h)/2))
    return net,own,f.blend
def run():
    net,own,q=compute();data=setup()
    ref=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag')
    a=[];b=[];buf={}
    for tag in tags+['offset_225']:
        h=Study(tag,data)
        center=h.M/(1+h.M**2)+q.loc[h.d].values/4
        prior=h.compute(center,h.r)
        assert abs(h.check_value+prior.sum()/h.den.sum()-ref.at[tag,'auc'])<1e-11
        for group,out in [(net,a),(own,b)]:
            for name,s in group.loc[h.d].items():
                delta=h.compute(center+s.values/4,h.r,tag=='validation')-prior
                r=h.report(delta);r['baseline']=ref.at[tag,'auc']
                out.append(dict(name=name,tag=tag,**r))
                if tag=='early':buf[name]=delta
        if tag=='early':early=h;early.ref=h.ref+prior
    summarize(a,P);summarize(b,D)
    np.savez_compressed(D/'pairs.npz',**buf)
    # stress_v202 calls its reference V194; V216 has a different baseline.
    stress(early,buf,D,'weaker_X')
    for k in ['blocks','pairwise']:
        f=D/(k+'.csv')
        t=pd.read_csv(f);t.ref=t.ref.replace({'V194':'V205'});t.to_csv(f,index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()
