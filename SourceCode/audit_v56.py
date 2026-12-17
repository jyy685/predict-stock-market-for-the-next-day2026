"""Audit existing out-of-fold predictions only. Run from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import pair_scores_v36 as old
from market_evaluation import compare_matrix
from explore_v54 import crossed
from validate_v55 import fit, data

OUT=Path("Results/V56")
def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"), index=False, float_format="%.12g")

def cmp(x):
    return .5+.5*np.sign(np.subtract.outer(x,x))

def profile(days,n,p,level,w):
    den=np.outer(p,n-p)
    m=cmp(level)
    ans=[]
    for offset in range(5):
        group=(np.arange(len(n))+offset)//5
        same=group[:,None]==group
        within=same & ~np.eye(len(n),dtype=bool)
        # Uniformly permute the scores inside each block independently.
        # Within a block every pair has expected credit 1/2 by symmetry.
        h=same/same.sum(1,keepdims=True)
        expected=h@m@h.T
        np.testing.assert_allclose(expected[same],.5)
        def pooled(a,mask):
            return (a*den)[mask].sum()/den[mask].sum()
        ans.append(dict(first=days[0],offset=offset,rate_sd=(p/n).std(),
            extreme=(abs(p/n-.5)>=.3).sum(),full=w.sum()/den.sum(),
            daily=np.mean(w.diagonal()/den.diagonal()),same_weight=den.trace()/den.sum(),
            within_gain=(w.trace()-.5*den.trace())/den.sum(),
            market=(den*m).sum()/den.sum(),oracle=(den*cmp(p/n)).sum()/den.sum(),
            time_only=(den*cmp(days)).sum()/den.sum(),shuffle=(den*expected).sum()/den.sum(),
            local_cross=pooled(m,within),between=pooled(m,~same),
            between_gain=((m-.5)*den)[~same].sum()/den.sum()))
    return ans

def coloring(k,rng,need=1000):
    # For each day, choose a free group uniformly. An unused group is also free.
    # Keep only balanced partitions. The first day can always be renamed group 0.
    ans=[]
    while need>0:
        n=4096
        free=np.tile(np.arange(k),(n,1))
        rows=np.arange(n)
        z=np.empty((n,50),dtype=np.int16)
        for j in range(50):
            options=k-min(j,11)
            pick=rng.integers(options,size=n)
            z[:,j]=free[rows,pick]
            free[rows,pick]=free[:,options-1] if j<11 else z[:,j-11]
        counts=np.zeros((n,k),int)
        np.add.at(counts,(rows[:,None],z),1)
        keep=z[np.ptp(counts,axis=1)<=1][:need]
        ans.append(keep)
        need-=len(keep)
    z=np.vstack(ans)
    assert all((z[:,j:]!=z[:,:-j]).all() for j in range(1,12))
    return z

def score_groups(z,k,mat):
    a=np.eye(k)[z].transpose(0,2,1).reshape(-1,50)
    # Sum each pair matrix over rows and columns in the same color.
    b=np.column_stack([((a@w)*a).sum(1) for w in mat])
    return (b[:,1:]/b[:,0,None]).reshape(len(z),k,-1).mean(1)

def colors(blocks,public):
    rng=np.random.default_rng(561216)
    rows=[]
    for k in range(12,17):
        allfold=[]
        for mat in blocks:
            fixed=np.arange(50)[None,:]%k
            z=fixed if k==12 else np.vstack([fixed,coloring(k,rng)])
            allfold.append(score_groups(z,k,mat))
        a=np.mean(allfold,axis=0)
        rank=rankdata(a[:,:11].round(9),axis=1)
        rho=((rank-6)@(rankdata(public)-6))/(np.linalg.norm(rank-6,axis=1)*np.linalg.norm(rankdata(public)-6))
        for j,x in enumerate(a):
            rows.append(dict(k=k,rep=j,rho=rho[j],V21=x[10],V52=x[11]-x[10],V54=x[12]-x[10],
                             V55_mix=x[13]-x[10],V57=x[14]-x[10],V55_dist52=x[15]-x[10]))
    t=pd.DataFrame(rows)
    save(t,"partitions")
    stats=[]
    for k,g in t.groupby("k"):
        for key in t.columns[2:]:
            fixed=g[key].iloc[0]
            s=g[key].iloc[1:]
            stats.append(dict(k=k,metric=key,fixed=fixed,mean=s.mean(),lo=s.quantile(.05),hi=s.quantile(.95),
                              positive=(s>0).mean(),below_fixed=(s<fixed).mean()))
    save(stats,"color_summary")
    print(pd.DataFrame(stats).round(5).to_string(index=False))
    np.testing.assert_allclose(t[t.rep==0].rho,pd.read_csv("Results/V53/spacing.csv").rho_phase.tail(5))

def check_archive():
    public=pd.read_csv("Results/V53/archive.csv").set_index("model").loc[list(old.NAMES)]
    rho=public.round(9).corr(method="spearman").public
    saved=pd.read_csv("Results/V53/agreement.csv").query("cohort=='all'").set_index("metric")
    np.testing.assert_allclose(rho[saved.index],saved.rho)
    v41=pd.read_csv("Results/V41/day_mechanism.csv").query("layer=='analyst'")
    v42=pd.read_csv("Results/V42/folds.csv").query("period in ['100','150','200']").groupby("model").pooled.mean()
    null=pd.read_csv("Results/V50/null.csv")
    v50=pd.read_csv("Results/V50/search_audit.csv")
    for s in v50.itertuples():
        a=null[(null.origin==s.origin)&(null.family==s.family)]
        assert (a.gain>=s.improvement).sum()==s.gain_ge and len(a)==199
    save([dict(rho.to_dict(),v41_gap=(v41.moran-v41.moran_null).mean(),v42_real=v42.G,
               v42_null=v42.G_null,v50_last_free=v50.query("origin==200 and family=='free'").gain_ge.iloc[0])],"archive")
    return public.public.to_numpy()

def sparse(d,y,s):
    days,n=np.unique(d,return_counts=True)
    assert len(days)==200 and days.max()==249
    edges=np.r_[0,n.cumsum()]
    p=np.add.reduceat(y.astype(float),edges[:-1])
    level=np.add.reduceat(s,edges[:-1])/n
    den=np.outer(p,n-p)
    wins=compare_matrix(y,s,edges)
    rows=[]
    for k in (16,17):
        for gap in (1,12):
            ix=old.draw(200,k,gap,5000,56+k*10+gap)
            assert np.diff(ix,axis=1).min()>=gap
            def sumw(w):
                return w[ix[:,:,None],ix[:,None,:]].sum((1,2))
            total=sumw(den)
            x=sumw(wins)/total
            first=np.isin(d,days[ix[0]])
            np.testing.assert_allclose(x[0],roc_auc_score(y[first],s[first]))
            oracle=sumw(den*cmp(p/n))/total
            market=sumw(den*cmp(level))/total
            same=den.diagonal()[ix].sum(1)/total
            required=(.70-.5)/(oracle-.5)
            rows.append(dict(k=k,min_gap=gap,draws=len(ix),unique_sets=len(np.unique(ix,axis=0)),
                mean=x.mean(),p05=np.quantile(x,.05),p95=np.quantile(x,.95),above70=(x>=.70).mean(),
                market=market.mean(),oracle=oracle.mean(),same_weight=same.mean(),
                actual_capture=np.median((market-.5)/(oracle-.5)),required70=np.median(required),
                oracle_ge70=(oracle>=.70).mean(),oracle_ge74730=(oracle>=.74730).mean()))
    save(rows,"frozen")
    print(pd.DataFrame(rows).round(5).to_string(index=False))

def run():
    public=check_archive()
    raw=[]
    stats=[]
    for key in ["Train","Validation"]:
        cols=["sample_id","Stk_enc","date_enc","label","up_lag0"]+[f"feature{i:03}" for i in [4,5,6,11,13,14]]
        df=pd.read_parquet(key+".parquet",columns=cols)
        assert df.sample_id.is_unique and not df.duplicated(["date_enc","Stk_enc"]).any()
        assert df.label.isin([0,1]).all()
        g=df.groupby("date_enc")
        a=g.label.agg(["mean","size"])
        for i in [11,13]:
            q=g[f"feature{i:03}"]
            a[f"iqr{i}"]=q.quantile(.75)-q.quantile(.25)
        a["liq_sd"]=g.feature014.std()
        a["up"]=df.up_lag0.replace(-1,np.nan).groupby(df.date_enc).mean()
        stats.append(a)
        print(key,len(df),len(a),df.up_lag0.eq(-1).sum(),(df[cols[5:8]]!=0).sum().to_list())
        raw.append(df)
    df=pd.concat(raw).sort_values(["date_enc","Stk_enc"])
    assert df.sample_id.is_unique
    save(pd.concat(stats).reset_index(),"panel")
    blocks,profiles,checks,rolling=[],[],[],[]
    for key in ["100","150","200","validation","early"]:
        with np.load(f"outputs/v21/{key}.npz") as file:
            d,y,s=file["date"],file["label"],file["V21"]
        if key=="early":
            keep=d<250
            d,y,s=d[keep],y[keep],s[keep]
        obs=df[df.date_enc.between(d.min(),d.max())]
        np.testing.assert_array_equal(d,obs.date_enc)
        np.testing.assert_array_equal(y,obs.label)
        if key=="early":
            sparse(d,y,s)
            continue
        days,n=np.unique(d,return_counts=True)
        edges=np.r_[0,n.cumsum()]
        p=np.add.reduceat(y.astype(float),edges[:-1])
        level=np.add.reduceat(s,edges[:-1])/n
        den=np.outer(p,n-p)
        w=compare_matrix(y,s,edges)
        np.testing.assert_allclose(w.sum()/den.sum(),roc_auc_score(y,s))
        for start in range(len(n)-24):
            sl=slice(start,start+25)
            val=profile(days[sl],n[sl],p[sl],level[sl],w[sl,sl])
            rolling.append(val[0])
            if start%25==0:
                profiles.extend(val)
                mask=(d>=days[start])&(d<=days[start+24])
                np.testing.assert_allclose(val[0]["market"],roc_auc_score(y[mask],level[d[mask]-days[0]]))
        if key=="validation":
            rawval,day,x,z=data.inputs("Validation")
            alt=fit(data.inputs(),250)(rawval[data.v.KEYS],day,x,z)
            np.testing.assert_array_equal(rawval.sample_id,obs.sample_id)
        else:
            with np.load(f"outputs/v52/cells/pred_{key}_{key}.npz") as cache:
                alt=cache["dispersion"]
        swap=crossed(s,alt,edges)
        mix=compare_matrix(y,swap["dist21_mixrank"],edges)
        row=dict(key=key,full=w.sum()/den.sum(),mixed=mix.sum()/den.sum(),
                 mix_daily=(mix.diagonal()/den.diagonal()).mean(),wins=(mix.diagonal()>w.diagonal()).sum())
        if key!="validation":
            t=old.panel(key)
            np.testing.assert_array_equal(t.wins[-1],w)
            v54=pd.read_csv("Results/V54/daily.csv").query("period==@key")
            v57=pd.read_csv("Results/V57/predictions.csv").query("date_enc in @days")
            def shifted(a,field,scale):
                np.testing.assert_array_equal(a.date_enc,days)
                return compare_matrix(y,s+np.repeat(a[field].to_numpy()*scale,n),edges)
            anchor=shifted(v54,"anchor",.1)
            wrong=np.subtract.outer(level,level)*np.subtract.outer(p/n,p/n)<0
            row["wrong"]=(anchor-w)[wrong].sum()/den.sum()
            row["other"]=(anchor-w)[~wrong].sum()/den.sum()
            blocks.append([den,*t.wins,compare_matrix(y,alt,edges),anchor,mix,shifted(v57,"shift",1),
                           compare_matrix(y,swap["dist52_rank21"],edges)])
        checks.append(row)
    a=pd.DataFrame(rolling)
    old25=pd.read_csv("Results/V55/rolling25.csv")
    for name in ("first","market","full","daily","oracle","rate_sd"):
        np.testing.assert_allclose(a[name],old25[name],atol=1e-9)
    np.testing.assert_allclose([checks[-1]["mixed"],checks[-1]["mix_daily"]],[.754999850428,.520996096776])
    assert checks[-1]["wins"]==5
    save(checks,"replication")
    save(profiles,"time_blocks")
    print(pd.DataFrame(profiles).query("offset==0").round(5).to_string(index=False))
    colors(blocks,public)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

