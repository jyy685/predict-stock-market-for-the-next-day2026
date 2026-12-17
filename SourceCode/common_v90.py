"""Use the same firms in both statement versions. No labels."""
import numpy as np
import pandas as pd
from latent_v90 import OUT, inputs, REPORT, RATIOS, compare


def run():
    old, ratios, _ = inputs(0)
    fields = ["Stk_enc",*[f"feature{k:03d}" for k in REPORT.values()]]
    new = pd.read_parquet("Train.parquet",columns=fields,filters=[("date_enc","==",118)]).set_index("Stk_enc").reindex(old.index)
    rows = []
    for name,(a,b) in RATIOS.items():
        cols = [f"feature{REPORT[k]:03d}" for k in (a,b)]
        ok = np.logical_and.reduce([np.isfinite(h[cols]).all(axis=1)&(h[cols]!=0).all(axis=1) for h in (old,new)])
        q = ratios[name].where(ok).to_numpy()
        for tag,h in [("old",old),("new",new)]:
            u,v = h[cols].to_numpy(float).T
            values = compare(q,u,v,old.index.to_numpy(),old.feature269.to_numpy(),np.random.default_rng(902216))
            rows.append(dict(statement=tag,name=name,**values))
    t = pd.DataFrame(rows)
    assert t.groupby("name").n.nunique().eq(1).all()
    t.to_csv(OUT/"common.csv",index=False)
    print(t.round(7).to_string(index=False))


if __name__=="__main__":
    run()
