"""Independent replay checks for V62. Only Train row features and stored metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from replay_v62 import CACHE,OUT,SEED,SIZE,old,features
import knn_day_model as cache_src

def test():
    net=pd.read_parquet("Features/network_features.parquet",columns=cache_src.NET_COLS,filters=[("date_enc","<",250)])
    redo=cache_src.build_day_table("Train",net)
    del net
    df,row,day=features()
    np.testing.assert_allclose(redo[day.columns],day,atol=1e-10,rtol=0,equal_nan=True)
    archived=pd.read_json("outputs/work/pairwise_pooled_results.json")
    archive=archived[(archived.period!="official")&(archived.n_pairs==SIZE)&(archived.lam==1.)]
    results=pd.read_csv(OUT/"folds.csv").query("seed==@SEED")
    cols=["pooled","daily","sparse"]
    np.testing.assert_array_equal(results[results.model=="bug"][cols].to_numpy().round(5),archive[cols].to_numpy().round(5))
    coefs=pd.read_csv(OUT/"coefficients.csv")
    checks=[]
    for start in [100,150,200]:
        train=df[df.date_enc<=start-2]
        raw=df[df.date_enc.between(start,start+49)]
        cols_day=old.standardise(day.loc[start:start+49],day.loc[:start-2])
        er=old.standardise(raw[row],train[row]).to_numpy()
        z=cols_day.loc[raw.date_enc].to_numpy()
        with np.load(CACHE/f"{start}.npz") as a:
            np.testing.assert_array_equal(a["date"],raw.date_enc)
            np.testing.assert_array_equal(a["label"],raw.label)
            for name in ["bug","fixed97","pooled","no_trio","no_net","row_logit"]:
                w=coefs[(coefs.start==start)&(coefs.model==name)].set_index("field").weight
                if name=="no_trio":
                    assert not w[["chg_iqr","turn_iqr","liq_sd"]].any()
                if name=="no_net":
                    assert not w[w.index.str.startswith(('sh_','ind_','ana_','nbr_'))].any()
                score=er@w[row].to_numpy()+z@w[day.columns].to_numpy()
                diff=score-a[name]
                # The row-level logistic regression has an unpenalized intercept.
                err=np.ptp(diff)
                assert err<1e-9
                auc=roc_auc_score(raw.label,a[name])
                archived_auc=results.loc[(results.start==start)&(results.model==name),"pooled"].item()
                assert abs(auc-archived_auc)<1e-12
                checks.append(dict(start=start,model=name,score_error_after_shift=err,auc_error=abs(auc-archived_auc)))
    pd.DataFrame(checks).to_csv(OUT/"checks.csv",index=False)
    print("Checked",len(checks),"predictions and 250 x 28 day features")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        test()

