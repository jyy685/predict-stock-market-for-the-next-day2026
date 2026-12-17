"""Paired calendar-block inference and negative controls for V59."""
import numpy as np
import pandas as pd
from bridge_v59 import OUT, R, GROUPS, SEED, KEY
from threadpoolctl import threadpool_limits

def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')

def run():
    d=pd.read_csv(OUT/'daily.csv')
    p=pd.read_csv(OUT/'placebo.csv')
    q=pd.read_csv(OUT/'leave_day.csv')
    df=d.merge(p,on=['day','kind'],validate='1:1')
    folds=[]
    summary=[]
    nulls=[]
    rng=np.random.default_rng(SEED+251)
    parts={}
    for size in [5,10]:
        start=rng.integers(50,size=(3000,3,50//size))
        parts[size]=((start[:,:,:,None]+np.arange(size))%50+50*np.arange(3)[None,:,None,None]).reshape(3000,150)
    samples=[]
    for k in GROUPS:
        a=df[df.kind==k].set_index("day").sort_index()
        np.testing.assert_array_equal(a.index,np.arange(250))
        stats=['next_effect','previous_effect','distance','retained_day0','different']
        stats += [z+s for z in KEY for s in ['_abs','_signed']]
        totals=['sources_total','cross_edges','candidates','pairs','sources','targets','controls','positive_pairs']
        for origin in (100,150,200,250):
            periods=[('past',a.loc[:origin-2]),('future',a.loc[origin:origin+49])] if origin<250 else [('all_held',a.loc[100:])]
            for period,s in periods:
                folds.append(dict(kind=k,origin=origin,period=period,first=s.index.min(),last=s.index.max(),
                                  **s[stats].mean().to_dict(),**s[totals].sum().to_dict(),
                                  match_fraction=s.pairs.sum()/s.candidates.sum(),
                                  days_positive=(s.next_effect>0).sum(),min_pairs=s.pairs.min(),max_pairs=s.pairs.max()))
        s=a.loc[100:]
        samples.append(s.next_effect.to_numpy())
        null=s[[f'fake_{i}' for i in range(R)]].mean().to_numpy()
        val=s.next_effect.mean()
        nulls.extend(dict(kind=k,trial=i,value=x) for i,x in enumerate(null))
        rows=dict(kind=k,mean=val,reverse=s.previous_effect.mean(),n_beaten=(val>null).sum(),
                  fake05=np.quantile(null,.05),fake95=np.quantile(null,.95),
                  n_positive_folds=(s.next_effect.to_numpy().reshape(3,50).mean(1)>0).sum())
        for size,ix in parts.items():
            for metric,values in [('effect',s.next_effect),('reverse',s.previous_effect),('excess',s.next_effect-s.previous_effect)]:
                lo,hi=np.quantile(values.to_numpy()[ix].mean(1),[.025,.975])
                rows[f'{metric}_lo{size}']=lo
                rows[f'{metric}_hi{size}']=hi
        rows['screen']=k=='unique' and rows['n_beaten']>=190 and rows['n_positive_folds']==3 and min(rows['effect_lo5'],rows['effect_lo10'])>0 and abs(rows['reverse'])<val
        summary.append(rows)
        if k=='unique':
            table=q.pivot(index='day',columns='reference_group',values='without').loc[100:]
            omitted=q.pivot(index='day',columns='reference_group',values='removed').loc[100:]
            adjusted=table.T.fillna(s.next_effect).mean(1)
            results=pd.DataFrame(dict(reference_group=table.columns,removed=omitted.sum().to_numpy(),
                                      effect=adjusted.to_numpy(),change=adjusted.to_numpy()-val))
            save(results,'leave')
            print('omission range',results.effect.min(),results.effect.max())
    x,y=samples
    outcomes=[]
    for size,ix in parts.items():
        lo,hi=np.quantile((x-y)[ix].mean(1),[.025,.975])
        outcomes.append(dict(block=size,unique_minus_multiple=(x-y).mean(),lo=lo,hi=hi))
    save(outcomes,'specificity')
    save(nulls,'null')
    save(folds,'folds')
    save(summary,'summary')
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    print(pd.DataFrame(folds).query("period!='past'").round(5).to_string(index=False))
    print(outcomes)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

