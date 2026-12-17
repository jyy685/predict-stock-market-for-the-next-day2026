"""Independent count check, block sensitivity and attribution for market-only scores."""
from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from verify_v136 import ref
from lattice_v143 import read,labels,FIELDS
from state_v151 import data
OUT=Path('Results/V152')
def verify():
    # Exhaustive toy allocation into opposite signs at fixed absolute moves.
    v=np.array([1,1,2,2,2,4,6])
    cross=[]
    for choice in combinations(range(7),3):
        i=np.zeros(len(v),bool)
        i[list(choice)]=1
        cross.append((v[i,None]==v[None,~i]).sum())
    np.testing.assert_allclose(np.mean(cross),12*8/42)
    # Check translation-integrated collision formula by all offsets.
    from lattice_v143 import collisions
    z=np.tile(np.arange(0,74,2),3)
    q=collisions(z,np.ones(len(z)))['s8']
    h=np.array([(z+i)//8 for i in range(8)])
    count=((h[:,:,None]==h[:,None,:]).sum((1,2))-len(z)).mean()
    np.testing.assert_allclose(8*len(z)*(len(z)-1)/count,q)
    # Raw exact repetitions. Recompute move lattice relative to observed flat anchor.
    from price_v14 import spacing
    f=data()
    raw=pd.read_parquet('Validation.parquet',columns=['date_enc','up_lag0','label']+FIELDS)
    def inv(s):
        c=s.value_counts().to_numpy()
        return len(s)*(len(s)-1)/sum(int(u)*(u-1) for u in c)
    rows=[]
    for d,g in raw.groupby('date_enc'):
        a=g.loc[g[FIELDS].ne(0).all(axis=1)&(g.up_lag0>=0)]
        q=inv(a.feature011)*inv(a.loc[a.feature011<=a.feature011.median(),'feature014'])
        r=a.feature013.to_numpy(float)-a.loc[a.up_lag0==0,'feature013'].max()
        step,_=spacing(r)
        v=np.rint(r/step).astype(int)
        v=v[(v!=0)&(abs(v)<15000)]
        counts=pd.Series(abs(v)).value_counts().to_numpy()
        n=len(v)
        x=(v>0).sum()
        y=n-x
        h=sum(int(u)*(u-1) for u in counts)/(n*(n-1))
        z=-np.sqrt(float(x*y))*h/np.sqrt((1+(x-1)*h)*(1+(y-1)*h))
        rows.append(dict(date_enc=d,Q=np.log(q),mirror=z))
    frame=pd.DataFrame(rows).set_index('date_enc')
    np.testing.assert_allclose(frame,f.loc[250:,frame.columns],atol=1.e-12,rtol=0)
    tr=f.loc[:248]
    scale=(frame-tr[frame.columns].median())/(tr[frame.columns].quantile(.75)-tr[frame.columns].quantile(.25))
    lo,hi=tr.span.quantile([.75,.95])
    weight=((f.span.loc[250:]-lo)/(hi-lo)).clip(0,1)
    pred=scale.mirror*(1-weight)+scale.Q*weight
    val=roc_auc_score(raw.label,raw.date_enc.map(pred))
    np.testing.assert_allclose(val,read('Results/V151/comparison.csv').loc['smooth.mirror_Q','validation'],atol=1.e-12,rtol=0)
    print('raw validation',val)
    return val
def run():
    val=verify()
    t=ref('long_early')
    days=t.days
    f=data()
    x=read('Results/V151/early.csv')[['mirror','Q','tail.mirror_Q','smooth.mirror_Q']].copy()
    x=x.join(read('Results/V147/early.csv')[['low.raw','ratio.turn.div']])
    lo,thr,hi=f.span.loc[:48].quantile([.75,.9,.95])
    w=((f.span.loc[days].to_numpy()-lo)/(hi-lo)).clip(0,1)
    a,b=x.mirror.to_numpy(),x.Q.to_numpy()
    np.testing.assert_allclose(a*(1-w)+b*w,x['smooth.mirror_Q'],atol=1e-12,rtol=0)
    x['constant']=a*(1-w.mean())+b*w.mean()
    x['equal']=(a+b)/2
    high=(f.span.loc[days].to_numpy()>thr).astype(int)
    state=high[:,None]+high[None,:]
    mask=(abs(days[:,None]-days[None,:])>=12)
    period=(days>=250).astype(int)
    era=period[:,None]+period[None,:]
    den=t.den*mask
    base=t.wins[0]*mask
    def delta(score):
        return (.5+.5*np.sign(score[:,None]-score[None,:]))*den-base
    starts=np.arange(50,275,25)
    rng=np.random.default_rng(152)
    weights=np.repeat(rng.multinomial(9,[1/9]*9,size=4096),25,axis=1).astype(float)
    def totals(u):return ((weights@u)*weights).sum(1)
    def omit(u):return u.sum()-u.sum(axis=1)-u.sum(axis=0)
    rows=[];removed=[]
    for key,h in x.items():
        v=delta(h.to_numpy())
        row=dict(key=key,delta=v.sum()/den.sum())
        for div,names in [(era,['train','cross','valid']),(state,['both_normal','different','both_high'])]:
            for j,k in enumerate(names):row[k]=v[div==j].sum()/den.sum()
            np.testing.assert_allclose(sum(row[k] for k in names),row['delta'])
        stat=totals(v)/totals(den)
        row['p05'],row['p95']=np.quantile(stat,[.05,.95])
        row['share_pos']=(stat>0).mean()
        each=omit(v)/omit(den)
        row['min_day'],row['max_day']=each.min(),each.max()
        for start in starts:
            keep=(days<start)|(days>=start+25)
            block=np.ix_(keep,keep)
            removed.append(dict(key=key,drop=start,delta=v[block].sum()/den[block].sum()))
        rows.append(row)
    table=pd.DataFrame(rows).set_index('key')
    blocks=pd.DataFrame(removed).pivot(index='key',columns='drop',values='delta')
    for k in ['smooth.mirror_Q','tail.mirror_Q']:
        np.testing.assert_allclose(table.loc[k,'delta'],read('Results/V151/comparison.csv').loc[k,'delta_whole'],atol=1.e-12,rtol=0)
    table.to_csv(OUT/'summary.csv')
    blocks.to_csv(OUT/'blocks.csv')
    def shift(k):
        u=np.roll(w,k)
        return delta(a*(1-u)+b*u).sum()/den.sum()
    offsets=np.array([shift(k) for k in range(len(w))])
    pd.DataFrame(dict(shift=np.arange(len(w)),delta=offsets)).to_csv(OUT/'placebo.csv',index=False)
    print(table.round(5).to_string())
    print(blocks.round(5).to_string())
    print('better shifts',sum(offsets[1:]>=offsets[0]),'of',len(w)-1)
    pd.DataFrame([dict(raw_validation=val,shifts_as_good=sum(offsets[1:]>=offsets[0]),shifts=len(w)-1)]).to_csv(OUT/'checks.csv',index=False)
    allrows=[]
    for k in range(147,152):
        z=read(f'Results/V{k}/comparison.csv')
        z.insert(0,'version',k)
        z.index.name='key'
        allrows.append(z)
    full=pd.concat(allrows)
    full.to_csv(OUT/'overview.csv')
    print('total',len(full),'passed',full.pass_all.sum())
if __name__=='__main__':
    with threadpool_limits(1):run()

