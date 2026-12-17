"""Post hoc gap sensitivity; no new model or selection criteria."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from market_evaluation import quadratic
from pair_scores_v36 import panel,draw,NAMES
from review_v24 import PRIMARY
from cells_v45 import OUT,CACHE


def run():
    intervals,stress = [],[]
    for period in [*PRIMARY,"frozen"]:
        history = panel(period)
        days = history.days
        n = len(days)
        with np.load(CACHE/(period+".npz")) as f:
            np.testing.assert_array_equal(days,np.unique(f["date"]))
            np.testing.assert_array_equal(f["pairs"],history.den)
            mat = f["local"]
        base = history.wins[NAMES.index("V21")]
        delta = mat-base
        dist = np.abs(np.subtract.outer(days,days))
        for k in range(6,19):
            phase = np.eye(k)[(days-days.min())%k].T
            subset = (dist>=k)&(dist%k==0)
            other = (dist>=k)&~subset
            def gain(mask):
                return delta[mask].sum()/history.den[mask].sum()
            intervals.append(dict(period=period,k=k,phase=(quadratic(phase,delta)/quadratic(phase,history.den)).mean(),
                                  pairs=subset.sum()//2,regular=gain(subset),other_pairs=other.sum()//2,
                                  other=gain(other),all_far=gain(dist>=k),
                                  within=delta.trace()/history.den.sum(),cross=(delta.sum()-delta.trace())/history.den.sum()))
        for k,gap in ([(8,12),(18,1)] if n==100 else [(4,12),(18,1)]):
            ix = draw(n,k,gap,5000,461216+int(days[0]))
            masks = np.zeros((len(ix),n))
            masks[np.arange(len(ix))[:,None],ix] = 1.
            den = quadratic(masks,history.den)
            for m,d in [("V45",delta),("V8-A",history.wins[NAMES.index("V8-A")]-base)]:
                a = quadratic(masks,d)/den
                stress.append(dict(period=period,model=m,k=k,gap=gap,mean=a.mean(),median=np.median(a),
                                   q05=np.quantile(a,.05),q95=np.quantile(a,.95),wins=(a>0).mean()))
    table = pd.DataFrame(intervals)
    summary = table[table.period!="frozen"].groupby("k").mean(numeric_only=True)
    target = pd.read_csv(OUT/"summary.csv").set_index("model").loc["local"]
    np.testing.assert_allclose(summary.loc[12,["phase","all_far"]],[target.gain_sparse12,target.gain_far],atol=1e-10)
    for name,data in [("gap_detail",table),("gaps",summary.reset_index()),("stress",pd.DataFrame(stress))]:
        data.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")
    print(summary.round(5).to_string())
    print(pd.DataFrame(stress).query("period=='frozen'").round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
