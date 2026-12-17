"""Export a single frozen local file. No submission or network code."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import event_v72 as e
import price_v14 as price
import features_v14 as ft

OUT=Path("Results/V73")
DEST=OUT/"Submission_V73_event_adaptive.csv"
ORIGINAL=Path("Results/V21/Submission_V21_price_network.csv")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def single(g,orig,beta,p0):
    assert g.date_enc.nunique()==1 and "label" not in g
    v,_=ft.snapshot(g)
    np.testing.assert_array_equal(g.sample_id,v.sample_id)
    x=e.events(v,.10)
    event=x@beta
    s=e.forecast(g.date_enc.to_numpy(),orig,event,x,event,x)
    w=min(1.,p0/max(x.any(1).mean(),1e-9))
    return w*s["replace"]+(1-w)*s["rank"]


def predict(raw,base,beta,p0):
    return np.concatenate([single(g,base.loc[g.sample_id].to_numpy(),beta,p0)
                           for _,g in raw.groupby("date_enc",sort=True)])


def export():
    meta=json.loads(ORIGINAL.with_name("manifest.json").read_text("utf-8-sig"))
    assert meta["train"]==[0,249] and meta["train_rows"]==794935
    assert meta["submission"]["sha256"]==digest(ORIGINAL)
    cal=meta["probability_mapping"]
    a,b=cal["intercept"],cal["slope"]
    assert b>0 and (OUT/"decision.md").exists()
    tr,v=e.panel("Train")
    x=e.events(v,.10)
    def fitted(end):
        use=tr.date_enc<=end
        beta=e.fit(tr[use],x[use])
        pct=pd.Series(x.any(1)).groupby(tr.date_enc).mean().loc[:end].median()
        return beta,float(pct)
    # Independent one-snapshot inference replay on historical OOF rows.
    hist=price.raw("Train")
    test_auc=[]
    for origin in [100,150,200]:
        rows=hist[hist.date_enc.between(origin,origin+49)]
        with np.load(f"outputs/v21/{origin}.npz") as z:
            np.testing.assert_array_equal(z["date"],rows.date_enc)
            base=pd.Series(z["V21"],index=rows.sample_id)
            actual=z["label"]
            np.testing.assert_array_equal(actual,tr.loc[rows.index,"label"])
        fresh=predict(rows,base,*fitted(origin-2))
        expected=pd.read_csv(OUT/"folds.csv").set_index(["period","name"]).loc[(str(origin),"adaptive"),"pooled"]
        test_auc.append(float(roc_auc_score(actual,fresh)))
        np.testing.assert_allclose(test_auc[-1],expected,rtol=0,atol=1e-12)
    beta,p0=fitted(249)
    template=pd.read_csv("Submission_sample.csv")
    old=pd.read_csv(ORIGINAL).set_index("sample_id").label
    assert list(template)==["sample_id","label"] and template.sample_id.is_unique
    assert old.index.is_unique and len(template)==len(old)==57138
    np.testing.assert_array_equal(template.sample_id,old.index)
    raw=price.raw("Test")
    assert len(raw)==len(template) and raw.sample_id.is_unique and not raw.sample_id.isin(tr.sample_id).any()
    np.testing.assert_array_equal(raw.date_enc.unique(),np.arange(275,293))
    scores=predict(raw,(logit(old)-a)/b,beta,p0)
    out=template.copy()
    out["label"]=pd.Series(expit(a+b*scores),index=raw.sample_id).loc[template.sample_id].to_numpy()
    content=out.to_csv(index=False,float_format="%.12f",lineterminator="\n").encode("utf-8")
    if DEST.exists() and DEST.read_bytes()!=content:
        raise RuntimeError("Existing candidate differs")
    if not DEST.exists():
        DEST.write_bytes(content)
    check=pd.read_csv(DEST)
    np.testing.assert_array_equal(check.sample_id,template.sample_id)
    assert list(check)==list(template) and np.isfinite(check.label).all() and check.label.between(0,1).all()
    assert check.label.nunique()>1
    verified=0
    for path in Path("Results").rglob("*.csv"):
        if path==DEST or "submission" not in path.name.lower():
            continue
        if path.stat().st_size<250000:
            continue
        f=pd.read_csv(path)
        if set(f)==set(template) and len(f)==len(template) and f.sample_id.is_unique:
            assert not np.allclose(f.set_index("sample_id").label.reindex(template.sample_id),
                                   check.label,rtol=0,atol=1e-10),path
            verified+=1
    result=dict(fit=[0,249],rows_train=len(tr),source=digest(ORIGINAL),decision=digest(OUT/"decision.md"),
                beta=dict(zip(e.LABELS,beta.tolist())),reference=p0,replay=test_auc,
                rows=len(check),minimum=check.label.min(),maximum=check.label.max(),
                verified_prior_files=verified,sha256=digest(DEST))
    (OUT/"manifest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        export()
