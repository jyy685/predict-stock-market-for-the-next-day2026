"""Check whether the highest-mass tick can signal a reversal."""
from anchor_v181 import KEY,rank,corr,np,pd,metrics,load,Path,threadpool_limits
D=Path('Results/V182')
def one(g):
    r,t,y=g[KEY[1:]].to_numpy(float).T
    ok=(r!=0)&(t!=0)
    r,t,y=[s[ok] for s in (r,t,y)]
    vals,cnt=np.unique(r,return_counts=True);m=vals[cnt.argmax()]
    M=-corr(rank(abs(r-m)),rank(t))
    p=2*np.mean(r>m)-1
    f=r[y==0].max();num=sum(r==f)
    z=dict(mode=M,above=p,flag=m!=f,N0=num,n=len(t))
    tail=rank(t)>0
    for label,v in [('low',~tail),('high',tail),('all',np.ones(len(r),bool))]:
        zero=np.sum((r==f)&v);den=max(1,zero)
        out=[]
        for name,side in [('neg',r<f),('pos',r>f)]:
            a,w=np.unique(r[side&v],return_counts=True)
            j=w.argmax()
            maxcount=w[j]
            out.append((maxcount,w@(w-1)))
            if label=='all':
                z[name]=maxcount;z[name+'Rank']=(r<=a[j]).mean()
                z[name+'MeanTurn']=(rank(t)[r==a[j]]+.5).mean()
        (neg,hneg),(pos,hpos)=out
        z[label+'_down']=neg/(neg+den)
        z[label+'_diff']=(neg-pos)/(neg+pos+den)
        z[label+'_collide']=(hneg-hpos)/(hneg+hpos+den*den)
    z['neg_margin']=z['neg']-num
    return z
def run():
    _,l=load()
    v=pd.read_csv('Results/V181/signals.csv',index_col=0,float_precision='round_trip')
    a=[]
    for k in ['Train','Validation']:
        for i,g in pd.read_parquet(k+'.parquet',columns=KEY).groupby('date_enc'):
            a.append(dict(day=i,**one(g)))
    f=pd.DataFrame(a).set_index('day')
    scores=v[['V174','all','high','flat_mode']].copy()
    scores['two_fields']=f['mode']+f.above*(v.V174-f['mode'])
    scores['two_ref']=f['mode']
    for c in f.filter(regex='_(diff|collide|down)$'):
        scores[c]=f[c]
        scores['continuous_'+c]=v['all']+f[c]*abs(v.spread)
    for margin in [-3,-1,0,1,3,5]:
        scores['margin'+str(margin)]=np.where(f.neg_margin>=margin,v.flat_mode,v['all'])
    f.to_csv(D/'mass.csv');scores.to_csv(D/'daily.csv')
    r=metrics(scores,l)
    r.to_csv(D/'scores.csv')
    print(f.iloc[:250].nlargest(3,'neg_margin')[['neg','N0','neg_margin']])
    print(f.loc[f.flag|(f.neg_margin>=0),['neg','pos','N0','neg_margin','negRank','negMeanTurn']])
    print(r[['main','farTr','cross','val','extTr','extVa','valHigher']].round(4).to_string())
    # All eight subsets of the observed disagreeing dates. Evaluation only.
    disagree=np.flatnonzero(abs(v.flat_mode-v['all'])>1e-12)
    assert len(disagree)==3
    p,n=l.to_numpy(float).T
    rows=[]
    for mask in range(8):
        omit=[i for k,i in enumerate(disagree) if mask&(1<<k)]
        d=np.setdiff1d(np.arange(250,275),omit)
        w=p[d,None]*(n-p)[None,d]
        for k in ['V174','all','flat_mode','two_fields']:
            q=scores[k].to_numpy()[d]
            rows.append(dict(omit='|'.join(map(str,omit)) or 'none',key=k,auc=.5+.5*(w*np.sign(q[:,None]-q[None,:])).sum()/w.sum()))
    z=pd.DataFrame(rows).pivot(index='omit',columns='key',values='auc')
    z.to_csv(D/'deletion.csv')
    print(z.round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
