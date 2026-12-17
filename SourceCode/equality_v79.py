"""Lock the sign and choice of simple price-equality frequencies on 99 days."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics
OUT=Path("Results/V79")
EPS=1.5e-5


def snapshot(g):
    assert "label" not in g and g.date_enc.nunique()==1
    valid=(g.v_missing==0)&(g.v_range>EPS)&(g.v_range<.29999)&(abs(g.v_ret)<.14999)
    g=g.loc[valid]
    c,o,top,bot,w,t=g[["v_ret","v_gap","v_pullback","v_bounce","v_range","feature011"]].to_numpy(float).T
    h,l=c+top,c-bot
    keep=(h<.098)&(l>-.098)&(t!=0)&(o<=h+EPS)&(o>=l-EPS)
    c,o,h,l,w,t=[v[keep] for v in [c,o,h,l,w,t]]
    assert len(t)>500
    oh,ol,ch,cl=[abs(v)<=EPS for v in [h-o,o-l,h-c,c-l]]
    pos=(l>EPS)
    neg=(h < -EPS)
    body=np.divide(c-o,1+o)
    hot=t>np.median(t)
    def spread(u):
        return u[hot].mean()-u[~hot].mean()
    return dict(open_flat=(abs(o)<=EPS).mean(),open_end=(oh|ol).mean(),
                open_balance=oh.mean()-ol.mean(),open_gap=(o>EPS).mean(),
                close_flat=(abs(c)<=EPS).mean(),close_end=(ch|cl).mean(),
                close_balance=ch.mean()-cl.mean(),close_up=(c>EPS).mean(),
                span_one=(pos|neg).mean(),span_balance=pos.mean()-neg.mean(),
                span_cross=((o*c<0)&(abs(o)>EPS)&(abs(c)>EPS)).mean(),
                span_touch=((abs(l)<=EPS)|(abs(h)<=EPS)).mean(),
                body_flat=(abs(c-o)<=EPS).mean(),body_full=((oh&cl)|(ol&ch)).mean(),
                body_size=np.median(abs(c-o)/w),body_reverse=((o*body<0)&(abs(o)>EPS)&(abs(body)>EPS)).mean(),
                turn_open=spread(oh|ol),turn_close=spread(ch|cl),
                turn_flat_o=spread(abs(o)<=EPS),turn_flat_c=spread(abs(c)<=EPS)),len(t)


def inputs():
    keys=["date_enc","Stk_enc","sample_id"]
    v=pd.read_parquet("outputs/v14/Train_features.parquet",
         columns=keys+["v_missing","v_gap","v_pullback","v_bounce","v_range","v_ret"])
    r=pd.read_parquet("Train.parquet",columns=keys+["feature011","label"])
    y=r.groupby("date_enc").label.agg(["sum","size"])
    x=v.merge(r.drop(columns="label"),on=keys,validate="1:1")
    assert len(x)==len(v)==len(r)
    data=[]
    for d,g in x.groupby("date_enc"):
        row,n=snapshot(g)
        data.append(dict(date_enc=d,n=n,**row))
    f=pd.DataFrame(data).set_index("date_enc")
    np.testing.assert_array_equal(f.index,np.arange(250))
    f.to_csv(OUT/"features.csv")
    return f.drop(columns="n"),y["sum"].to_numpy(),y["size"].to_numpy()


def chooser(x,p,n):
    # Shuffle positive counts and denominators as pairs, never the evaluation data.
    rng=np.random.default_rng(791216)
    blocks=np.split(np.arange(99),np.arange(5,99,5))
    ix=np.vstack([np.arange(99)]+[np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]) for _ in range(499)])
    i,j=np.triu_indices(33,1)
    gains=[]
    for a in [0,33,66]:
        ind=ix[:,a:a+33]
        u,v=p[ind],n[ind]-p[ind]
        weights=(u[:,i]*v[:,j]-u[:,j]*v[:,i])/(2*u.sum(1)*v.sum(1))[:,None]
        signs=np.sign(x[a+i]-x[a+j])
        gains.append(weights@signs)
    return np.mean(gains,axis=0)


def run():
    f,p,n=inputs()
    x=f.to_numpy()
    effect=chooser(x,p,n)
    sign=np.where(effect>=0,1,-1)
    for j in range(x.shape[1]):
        actual=np.mean([metrics(x[k:k+33,j],p[k:k+33],n[k:k+33])["auc"] for k in [0,33,66]])
        np.testing.assert_allclose(actual,.5+effect[0,j],rtol=0,atol=1e-12)
    z=np.zeros_like(x)
    for j in range(x.shape[1]):
        ref=np.sort(x[:99,j])
        z[:,j]=(np.searchsorted(ref,x[:,j],"left")+np.searchsorted(ref,x[:,j],"right"))/198-.5
    groups=abs(effect).reshape(-1,5,4).argmax(2)+np.arange(5)*4
    best=abs(effect).argmax(1)
    masks=np.eye(x.shape[1])
    mixtures=dict(five=masks[groups].mean(1),single=masks[best],all=np.full_like(sign,1/20,dtype=float))
    rows=[]
    for j,k in enumerate(f.columns):
        rows.append(dict(name=k,orientation=sign[0,j],selected=j in groups[0],best=j==best[0],
                         fit_auc=.5+abs(effect[0,j])))
    selected=pd.DataFrame(rows)
    selected.to_csv(OUT/"selection.csv",index=False)
    print(selected[selected.selected].to_string(index=False))
    scores={k:np.round(z@(w*sign).T,10) for k,w in mixtures.items()}
    first=pd.DataFrame({k:v[:,0] for k,v in scores.items()})
    for j,k in enumerate(f.columns):
        first[k]=x[:,j]*sign[0,j]
    first.iloc[100:].to_csv(OUT/"daily.csv",index_label="date_enc")
    rows=[]
    for start in (100,150,200):
        q=np.arange(start,start+50)
        for k in first:
            rows.append(dict(start=start,name=k,**metrics(first[k].to_numpy()[q],p[q],n[q])))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/"folds.csv",index=False)
    s=t.pivot(index="name",columns="start",values="auc").join(t.groupby("name")[["auc","far","fixed12"]].mean())
    print(s.sort_values("auc",ascending=False).round(5).to_string())
    s.to_csv(OUT/"summary.csv")
    tests={}
    for k,v in scores.items():
        av=[]
        for a in [100,150,200]:
            i,j=np.triu_indices(50,1)
            u=p[a:a+50]
            neg=n[a:a+50]-u
            wt=(u[i]*neg[j]-u[j]*neg[i])/(2*u.sum()*neg.sum())
            av.append(.5+wt@np.sign(v[a+i]-v[a+j]))
        dist=np.mean(av,axis=0)
        np.testing.assert_allclose(dist[0],s.loc[k,"auc"])
        print(k,"beats",int((dist[0]>dist[1:]).sum()),"q95",np.quantile(dist[1:],.95))
        tests[k]=dist
    pd.DataFrame(tests).to_csv(OUT/"permutation.csv",index_label="draw")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
