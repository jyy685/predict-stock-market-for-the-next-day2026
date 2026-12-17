"""Retrospective date-order coverage on common Train-only forecast blocks."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
OUT=Path("Results/V61")
ORIGINS=[100,150,200]
FIELDS={14:"raw_control raw_price m_gap m_intra m_actual m_tails m_turn m_all shape order level flow nongraph",
16:"raw_day raw_full mix_full mix_common mix_plain mix_half",18:"price response paired w25 with_graph no_id",
19:"adjust_turn adjust_liquidity adjust_pressure adjust_tick adjust_activity adjust_all raw_market tick grid both",
20:"stable hedge",21:"V12 V15 V19 V21",27:"band20 ordinal20 median20 replace equal20 binary20 raw20 ordinal10 ordinal30",
29:"hurdle binary move penalty",31:"new_network legacy25 fixed pooled pooled_half new_plain",
33:"shrink20 global20 scaled20 local20 high20",35:"limit",38:"increment price full",
47:"expanded within",48:"linear quadratic linear_stock quadratic_stock",
49:"set set_prior off off_prior",60:"point two fixed integral rank_point rank_fixed rank_integral"}
def save(x,name):
    pd.DataFrame(x).to_csv(OUT/(name+'.csv'),index=False,float_format="%.12g")

def audit(raw,origin):
    q=raw[raw.date_enc.between(origin,origin+49)]
    d=q.date_enc.to_numpy()
    y=q.label.to_numpy()
    days,n=np.unique(d,return_counts=True)
    indices=np.r_[0,n.cumsum()[:-1]]
    pos=np.add.reduceat(y.astype(float),indices)
    records={}
    def add(name,values):
        assert values.shape in [(len(q),),(50,)] and np.isfinite(values).all(),name
        vec=values if len(values)==50 else np.add.reduceat(values.astype(float),indices)/n
        records[name]=np.round(vec,8)
    df=pd.read_csv('outputs/market_v5/daily_diagnostics.csv')
    for name,g in df[df.fold==str(origin)].groupby('variant'):
        if name in ['placebo','row_shuffled','correct_shuffled']: continue
        np.testing.assert_array_equal(g.date_enc,days)
        np.testing.assert_allclose(g.actual,pos/n,atol=1e-8)
        add('V5/'+name,g['level'].to_numpy())
    a=pd.read_parquet(f'outputs/v10/baseline_{origin}.parquet',filters=[('date_enc','<=',origin+49),('date_enc','>=',origin)])
    np.testing.assert_array_equal(a.sample_id,q.sample_id)
    for k in ['v6c_trend','industry_joint']:add("V10/"+k,a[k].to_numpy())
    for ver,fields in FIELDS.items():
        path=Path('outputs')/f'v{ver}'
        tag=f'scores_{origin}_{origin}' if ver in [47,48,49] else f'scores_{origin}' if ver==16 else str(origin)
        if ver in [47,48,49]:
            with np.load(path/f'{origin}.npz') as check:np.testing.assert_array_equal(check['date'],d)
        with np.load(path/(tag+'.npz')) as z:
            for col in ['date','dates','label']:
                if col in z.files:np.testing.assert_array_equal(z[col],y if col=='label' else d)
            for field in fields.split():add(f"V{ver}/"+field,z[field])
    for branch in ['net','cells']:
        with np.load(f'outputs/v52/{branch}/{origin}.npz') as check:np.testing.assert_array_equal(check['date'],d)
        with np.load(f'outputs/v52/{branch}/pred_{origin}_{origin}.npz') as z:
            for field in ['five','regime','dispersion']:add('V52/'+branch+'_'+field,z[field])
    for ver,fields in [(50,'B D free anchor five'),(54,'anchor linear direct')]:
        df=pd.read_csv(f'Results/V{ver}/daily.csv')
        g=df[df.period.astype(str)==str(origin)]
        np.testing.assert_array_equal(g.date_enc,days)
        np.testing.assert_allclose(g.actual,pos/n)
        for k in fields.split(): add(f'V{ver}/'+k,g[k].to_numpy())
    scores=pd.DataFrame(records,index=days)
    keep=scores.std()>1e-7
    print(origin,'no day ordering',scores.columns[~keep].tolist())
    scores=scores.loc[:,keep]
    mat=scores.to_numpy().T
    i,j=np.triu_indices(50,1)
    signs=np.sign(mat[:,i]-mat[:,j])
    den=np.outer(pos,n-pos)
    auc=.5+.5*(signs@(den[i,j]-den[j,i]))/den.sum()
    np.testing.assert_allclose(auc[scores.columns.get_loc("V21/V21")],roc_auc_score(y,np.repeat(scores["V21/V21"],n)))
    return scores,signs,pd.Series(auc,index=scores.columns)

def run():
    raw=pd.read_parquet("Train.parquet",columns=['date_enc','Stk_enc','sample_id','label']).sort_values(['date_enc','Stk_enc'])
    scores,signs,auc=zip(*(audit(raw,k) for k in ORIGINS))
    names=scores[0].columns
    assert all(x.columns.equals(names) for x in scores)
    save(pd.concat(scores).reset_index(names='date_enc'),'daily')
    x=np.hstack(signs)
    i=names.get_loc("V21/V21")
    match=(x==x[i]).mean(1)
    _,first,groups=np.unique(x,axis=0,return_index=True,return_inverse=True)
    rows=pd.DataFrame(dict(model=names,version=names.str.split('/').str[0],
        equivalent=names[first[groups]],same=match,flips=(x*x[i]<0).sum(1),ties=(x==0).sum(1)))
    for k,y in zip(ORIGINS,auc):rows[str(k)]=y.to_numpy()
    rows["mean"]=np.mean(auc,axis=0)
    save(rows,'routes')
    stat=[]
    for key,sel in [('all',rows),('early',rows[rows.version=='V5']),('later',rows[rows.version!='V5']),
                    ('dedup',rows.iloc[first])]+list(rows.groupby('version',sort=False)):
        a=x[sel.index]
        b=a/np.linalg.norm(a,axis=1,keepdims=True)
        r=b@b.T
        stat.append(dict(group=key,n=len(sel),unique_orders=len(np.unique(a,axis=0)),
                         identical=(sel.same==1).sum(),agree95=(sel.same>=.95).sum(),
                         median=sel.same.median(),participation=len(sel)**2/(r**2).sum()))
    weights=1/rows.groupby("version").version.transform("size").to_numpy()
    weights/=weights.sum()
    b=x/np.linalg.norm(x,axis=1,keepdims=True)
    rv=1/(weights@((b@b.T)**2)@weights)
    save(stat,'coverage')
    print(pd.DataFrame(stat).round(3).to_string(index=False))
    print('version balanced',rv)
    save([dict(participation=rv,identical=weights@(match==1),agree95=weights@(match>=.95))],'balanced')
    replay=[]
    for idx in [1,2]:
        for key,g in [('all',rows),('different',rows[(np.hstack(signs[:idx])==np.hstack(signs[:idx])[i]).mean(1)<.8])]:
            prev=g[[str(o) for o in ORIGINS[:idx]]].mean(axis=1)
            best=prev.idxmax()
            replay.append(dict(group=key,next_start=ORIGINS[idx],winner=names[best],past=prev[best],
                           next_auc=auc[idx].iloc[best],n=len(g)))
    save(replay,'replay')
    print(replay)
    print(rows[rows.same<.8].nlargest(8,"mean").round(4).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
