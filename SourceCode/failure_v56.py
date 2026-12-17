"""Post-hoc decomposition. No selection on these numbers."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from audit_v56 import cmp, save
from validate_v55 import data, fit, f, crossed


def main():
    train=data.inputs()
    rows, daily=[],[]
    for start in (100,150,200,250):
        if start==250:
            tag="validation"
            raw,day,x,z=data.inputs("Validation")
            alt=fit(train,250)(raw[data.v.KEYS],day,x,z)
        else:
            tag=str(start)
            day=train[1].loc[start:start+49]
            with np.load(f"outputs/v52/cells/pred_{start}_{start}.npz") as g:
                alt=g["dispersion"]
        hist=train[1].iloc[:start-1]
        design,_=data.v.context(hist,day)
        _,D,P,_,_=design[len(hist):].T
        with np.load(f"outputs/v21/{tag}.npz") as g:
            b=f.Block(g["date"],g["label"],g["V21"])
        np.testing.assert_array_equal(day.index,b.days)
        altlevel=np.add.reduceat(alt,b.bounds[:-1])/np.diff(b.bounds)
        dist=crossed(b.base,alt,b.bounds)["dist52_rank21"]
        changes=f.ev.compare_matrix(b.y,dist,b.bounds)-b.wins["V21"]
        cols=data.v.CONTEXT[:2]
        out=(day[cols]>hist[cols].max()).any(axis=1).to_numpy()
        mask=out[:,None]|out[None,:]
        levels={"V21":b.level,"V52":altlevel,"D":D,"P":P,"B":D+.25*P}
        auc={k:(cmp(v)*b.pairs).sum()/b.pairs.sum() for k,v in levels.items()}
        idgain=(changes.trace()/b.pairs.sum())
        rows.append(dict(start=start,days=len(day),above_max=out.sum(),pair_weight=b.pairs[mask].sum()/b.pairs.sum(),
                         change_out=changes[mask].sum()/b.pairs.sum(),change_rest=changes[~mask].sum()/b.pairs.sum(),
                         market_change=auc["V52"]-auc["V21"],stock_overlap=changes.sum()/b.pairs.sum()-auc["V52"]+auc["V21"]-idgain,
                         within=idgain,**auc))
        daily.append(pd.DataFrame(dict(date_enc=b.days,actual=b.rate,above_max=out,**levels)))
    save(rows,"failure")
    save(pd.concat(daily),"levels")
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    print(daily[-1].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
