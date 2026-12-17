"""Checks of the V37 decomposition, chronology, null and scoring conventions."""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import evaluate_v37 as review
import overnight_v37 as v


def synthetic():
    rng = np.random.default_rng(173)
    x = pd.DataFrame(rng.normal(size=(150,len(v.INPUT))),columns=v.INPUT)
    x["R"] = .8+.02*x.R+.01*x["A"]
    return x,pd.Series(rng.uniform(size=len(x)))


class Tests(unittest.TestCase):
    def test_pure_sources_and_order(self):
        n,d = v.interval([1.04,1,1],[1,1.04,1],[1,1.04,1.03],[1,1,.97])
        self.assertAlmostEqual(n[0],np.log(1.04)**2)
        self.assertAlmostEqual(d[1],(1.5-2*np.log(2.))*np.log(1.04)**2)
        self.assertAlmostEqual(d[2],.5*np.log(1.03/.97)**2)
        np.testing.assert_array_equal(n[1:],0)
        self.assertEqual(d[0],0)
        # A sub-tolerance high/close discrepancy is normalized, but a larger one fails.
        nx,dx = v.interval(1,1.04,1.04-1e-7,1.)
        self.assertAlmostEqual(dx,d[1])
        for bad in [(1,1.02,1.01,.99),(1,.98,1,.99),(.98,1,1,0)]:
            with self.assertRaises(ValueError):
                v.interval(*bad)

    def test_robust_share(self):
        moves = np.array([.01,.02,.03,.04,-.01,-.02,-.03,-.04])
        n = np.array([1,3,8,100,2,5,7,120.])*1e-6
        d = np.array([10,4,15,21,11,20,8,1.])*1e-6
        a,null = v.sources(moves,n,d,24)
        b,other = v.sources(moves[::-1],n[::-1],d[::-1],24)
        c,_ = v.sources(moves,d,n,0)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(null,other)
        self.assertAlmostEqual(a["R"]+c["R"],1)
        self.assertAlmostEqual(a["T"],c["T"])
        for mask,name in [(moves>0,"up"),(moves<0,"down")]:
            e = (d+n)[mask]
            w = np.minimum(e,np.quantile(e,.9))
            expected = np.sum(d[mask]*w/e)/w.sum()
            self.assertAlmostEqual(expected,a["intra_share_"+name])
            self.assertAlmostEqual(a["cond_mean_"+name],w.mean())
        self.assertGreater(np.std(null),0)

    def test_projection(self):
        x,y = synthetic()
        model,pred = review.fit(100,100,149,x,y)
        p = v.design(x,model.reference)
        z = np.column_stack([np.ones(len(x)),p])
        b = np.linalg.lstsq(z[:99],x.R.iloc[:99].to_numpy(),rcond=None)[0]
        residual = x.R.to_numpy()-z@b
        design = np.column_stack([p,residual])
        scale = design[:99].std(axis=0)
        joint = Ridge(alpha=99).fit(design[:99]/scale,y.iloc[:99])
        np.testing.assert_allclose(pred.augmented,joint.predict(design[100:]/scale),atol=1e-12)
        np.testing.assert_allclose(pred.change,pred.augmented-pred.control,atol=1e-12)
        self.assertLessEqual(pred["shift"].abs().max(),.08)

    def test_time_and_labels(self):
        x,y = synthetic()
        model,pred = review.fit(100,100,149,x,y)
        for j in (100,130,149):
            np.testing.assert_allclose(pred.loc[j],model.predict(x.loc[[j]]).iloc[0],atol=1e-12)
        for bad in [x.iloc[:100],x.iloc[1:100],x.iloc[:99].assign(label=y)]:
            with self.assertRaises(ValueError):
                v.fit_prefix(100,bad,y.loc[bad.index])
        with self.assertRaises(ValueError):
            model.predict(x.loc[[99]])
        with self.assertRaises(ValueError):
            model.predict(x.loc[[100]].assign(R=1.1))
        with self.assertRaises(ValueError):
            v.history("other")

    def test_precise_single_day(self):
        fields = v.KEYS+v.RAW
        raw = pd.read_parquet("Train.parquet",columns=fields,filters=[("date_enc","==",35)],use_threads=False)
        x = v.inputs(raw)
        other = v.inputs(raw.sample(frac=1,random_state=10))
        np.testing.assert_array_equal(x,other)
        with self.assertRaises(ValueError):
            v.inputs(raw.assign(label=0))
        with self.assertRaises(ValueError):
            v.inputs(pd.concat([raw,raw]))

    def test_matching(self):
        x = pd.DataFrame(0.,index=np.arange(5),columns=v.INPUT)
        x["breadth"] = [.42,.49,.44,.38,.90]
        x["R"] = [.90,.91,.80,.81,.94]
        z = pd.Series([1,1,-1,-1,1])
        m = v.matched(x,z)
        self.assertEqual({(r["high"],r["low"]) for r in m},{(0,3),(1,2)})
        x.loc[3,"T"] = .13
        self.assertEqual(len(v.matched(x,z)),1)
        self.assertEqual(v.matched(x,z*0),[])

    def test_full_window(self):
        rng = np.random.default_rng(4)
        x,y = synthetic()
        _,pred = review.fit(100,100,149,x,y)
        dates = np.repeat(pred.index,50)
        outcome = rng.integers(0,2,(50,50))
        outcome[:,0],outcome[:,1] = 0,1
        block = review.Block(dates,outcome.ravel(),rng.normal(size=len(dates)))
        observed = pd.Series(outcome.mean(axis=1),index=pred.index)
        rows,stats,phases,day = review.run_scores("synthetic",100,block,pred,observed)
        self.assertEqual(stats["all_far"],741)
        self.assertEqual(stats["fixed_pairs"],80)
        self.assertEqual(len(phases),12)
        self.assertEqual(rows[1]["gain_daily"],0)
        self.assertAlmostEqual(rows[1]["gain_sparse12"],stats["full_equal"])
        np.testing.assert_allclose(day.V37-day.V21,day["shift"],atol=1e-12)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main()
