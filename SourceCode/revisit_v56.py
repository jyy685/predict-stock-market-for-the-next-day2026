"""Two post-hoc checks. No change to V55 or V57 archives."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from validate_v55 import data, fit, crossed, f
from evaluate_v57 import bootstrap, quadratic
from audit_v56 import save


def industry():
    g=pd.read_csv("Results/V57/daily.csv")
    y=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.mean()
    np.testing.assert_array_equal(g.date_enc,y.index)
    x=np.column_stack([np.ones(len(y)),g.breadth,g.week])
    rng=np.random.default_rng(561217)
    draws,rows=[],[]
    for k in (100,150,200):
        tr=slice(0,k-1)
        model=np.linalg.pinv(x[tr])
        z=g.ind_gap.to_numpy()-x@(model@g.ind_gap.to_numpy()[tr])
        z/=z[tr].std()
        residual=y.to_numpy()[tr]-x[tr]@(model@y.to_numpy()[tr])
        beta=(z[tr]@residual)/(2*(k-1))
        shift=np.clip(.2*z[k:k+50]*beta/y.to_numpy()[tr].std(),-.12,.12)
        with np.load(f"outputs/v21/{k}.npz") as a:
            b=f.Block(a["date"],a["label"],a["V21"])
        np.testing.assert_allclose(b.rate,y.to_numpy()[k:k+50])
        w=f.ev.compare_matrix(b.y,b.base+shift[b.idx],b.bounds)
        diff=w-b.wins["V21"]
        np.testing.assert_allclose(diff.diagonal(),0)
        m=bootstrap(50,rng)
        draws.append(quadratic(m,diff)/quadratic(m,b.pairs))
        rows.append(dict(start=k,beta=beta,**b.compare("industry","V21",w)))
    table=pd.DataFrame(rows)
    save(rows,"industry")
    lo,hi=np.quantile(np.mean(draws,axis=0),[.025,.975])
    result=dict(**table[["gain_pooled","gain_sparse12","gain_far","gain_four"]].mean().to_dict(),low=lo,high=hi)
    print(result)
    save([result],"industry_summary")


def validation():
    raw,day,x,z=data.inputs("Validation")
    alt=fit(data.inputs(),250)(raw[data.v.KEYS],day,x,z)
    with np.load("outputs/v21/validation.npz") as a:
        np.testing.assert_array_equal(raw.label,a["label"])
        np.testing.assert_array_equal(raw.date_enc,a["date"])
        b=f.Block(a["date"],a["label"],a["V21"])
    new=crossed(b.base,alt,b.bounds)["dist52_rank21"]
    _,w,_,_,_=f.ev.block_metrics(b.y,b.date,new)
    row=b.compare("dist52_rank21","V21",w)
    print(row)
    save([row],"revisit")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        industry()
        validation()
