"""After-the-fact attribution of the locked candidate's AUC to clipping groups."""
import numpy as np
import pandas as pd
import market_evaluation as ev
import reopen_v70 as main


def run():
    table=pd.read_csv(main.OUT/"daily.csv")
    checks=pd.read_csv(main.OUT/"folds.csv")
    rows=[]
    for period in ["100","150","200","validation"]:
        group=table[table.period==period].set_index("date_enc")
        with np.load(f"outputs/v21/{period}.npz") as f:
            d,y,x=f["date"],f["label"].astype(float),f["V21"].astype(float)
        start=d.min()
        np.testing.assert_array_equal(np.unique(d),group.index)
        new=x+group.loc[d,"shift"].to_numpy()
        _,oldwins,den,oldlevel,_=ev.block_metrics(y,d,x)
        _,newwins,_,newlevel,_=ev.block_metrics(y,d,new)
        delta=(newwins-oldwins)/den.sum()
        changed=np.subtract.outer(oldlevel,oldlevel)*np.subtract.outer(newlevel,newlevel)<0
        np.testing.assert_allclose(delta.sum(),checks.loc[
            (checks.period==period)&(checks.model==main.MAIN),"gain_pooled"].item(),atol=1e-8,rtol=0)
        capped=(abs(group["shift"].to_numpy())>=.08-1e-12).astype(int)
        c=np.add.outer(capped,capped)
        for k in range(3):
            mask=c==k
            rows.append(dict(period=period,capped_days=k,distinct_pairs=int(np.triu(mask,1).sum()),
                             share=den[mask].sum()/den.sum(),gain=delta[mask].sum(),
                             changed=delta[mask&changed].sum(),unchanged=delta[mask&~changed].sum(),
                             positive_shift=int((group["shift"]>0).sum())))
    main.save(rows,"saturation")
    print(pd.DataFrame(rows).round(7).to_string(index=False))


if __name__=="__main__":
    run()
