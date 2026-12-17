"""Check V53 to V55 output, time boundaries and interpretation."""
import unittest
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from explore_v54 import f, build, tendency, transfer, crossed, B, A
import shared_v47 as data
from validate_v55 import fit
from diagnose_v55 import table
from history_v53 import OUT


class Check(unittest.TestCase):
    def test_history(self):
        d = pd.read_csv(OUT/"archive.csv")
        self.assertEqual(len(d),11)
        for _,r in pd.read_csv(OUT/"agreement.csv").iterrows():
            a = d.iloc[:int(r.n)]
            v = a[r.metric].to_numpy()
            delta = np.subtract.outer(v,v)
            correct = (np.subtract.outer(a.public.to_numpy(),a.public.to_numpy())*delta>0)&(abs(delta)>1e-9)
            self.assertEqual(np.triu(correct,1).sum(),r.correct)
        k = pd.read_csv(OUT/"spacing_folds.csv")
        for m in d.model:
            self.assertAlmostEqual(k.loc[(k.model==m)&(k.step==12),"phase"].mean(),
                                   d.loc[d.model==m,"sparse"].iloc[0],places=8)

    def test_symmetry(self):
        rng = np.random.default_rng(12)
        q = rng.normal(size=(4,8))
        def predict(x):
            p = (x[:,0]+x[:,8]>0)*.7
            return np.column_stack([1-p,p])
        t = tendency(predict,q,q)
        np.testing.assert_allclose(t+t.T,1)
        np.testing.assert_allclose(t.diagonal(),.5)

    def test_forecast(self):
        _,x,y,_ = f.inputs()
        model = build(x.iloc[:99],y[:99])
        a = model(x.loc[100:104])
        np.testing.assert_allclose(a[:1],model(x.loc[[100]]),atol=1e-10)
        tab = pd.read_csv(A/"daily.csv")
        stored = tab[tab.period=="100"].iloc[:5][["anchor","linear","direct"]]
        np.testing.assert_allclose(stored,a,atol=1e-10)

    def test_transfer(self):
        a,b = np.array([3,2,5,1]),np.array([7,17,5,10])
        s = transfer(a,b)
        np.testing.assert_array_equal(np.sort(s),np.sort(b))
        np.testing.assert_array_equal(np.argsort(s),np.argsort(a))
        np.testing.assert_array_equal(transfer([0,0,1],[4,7,8]),[5.5,5.5,8])
        one = crossed(a,b,[0,4])
        both = crossed(np.r_[a,b],np.r_[b,a],[0,4,8])
        for k in one:
            np.testing.assert_array_equal(one[k],both[k][:4])

    def test_isolated_training(self):
        keys,day,x,z = data.inputs()
        mask = keys.date_enc.between(75,75)
        def score(k):
            fn = fit((k,day,x,z),75)
            with self.assertRaises(ValueError):
                fn(keys.loc[mask],day.loc[[75]],x[mask],z[mask])
            return fn(keys.loc[mask,data.v.KEYS],day.loc[[75]],x[mask],z[mask])
        changed = keys.copy()
        edge = changed.date_enc>=74
        changed.loc[edge,"label"] = 1-changed.loc[edge,"label"]
        np.testing.assert_array_equal(score(keys),score(changed))

    def test_decomposition(self):
        src = pd.read_csv(B/"sources.csv")
        for path in [A,B]:
            folds = pd.read_csv(path/"folds.csv")
            for _,r in folds[folds.period.isin(f.PRIMARY)].iterrows():
                row = src[(src.model==r.model)&(src.period==int(r.period))].iloc[0]
                self.assertAlmostEqual(row.wrong+row.same+row.other_cross,r.gain_pooled,places=9)
        d = pd.read_csv(B/"attribution.csv").iloc[0]
        self.assertAlmostEqual(d.validation-d.historical,d.opportunity+d.capture+d.stock_effect,places=9)

    def test_oracle(self):
        z = np.load("outputs/v21/100.npz")
        block = f.Block(z["date"],z["label"],z["V21"])
        df = table(block)
        for i in [0,13,25]:
            mask = (block.idx>=i)&(block.idx<i+25)
            for k,s in [("oracle",block.rate[block.idx]),("market",block.level[block.idx]),("full",block.base)]:
                self.assertAlmostEqual(df.at[i,k],roc_auc_score(block.y[mask],s[mask]),places=10)

    def test_validation(self):
        day = pd.read_csv(B/"validation_days.csv")
        self.assertEqual(day.date_enc.tolist(),list(range(250,275)))
        row = pd.read_csv(B/"validation.csv").iloc[1]
        self.assertEqual(row.fit_end,248)
        self.assertAlmostEqual(day.gain.mean(),row.gain_daily,places=9)
        self.assertEqual((day.gain>0).sum(),row.days_won)
        self.assertLess(row.max_error,1e-12)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
