"""Synthetic checks for V32 feature accounting, leakage, projection and scoring."""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import evaluate_v32 as review


def sample():
    rng = np.random.default_rng(32)
    x = pd.DataFrame(rng.normal(size=(125,len(a.INPUT))),columns=a.INPUT)
    x[a.Z[1]] = np.round(x[a.Z[1]],1)
    x["A"] += 3*x[a.B[1]]+.6*x[a.Z[0]]
    return x,pd.Series(rng.uniform(size=len(x)))


class Tests(unittest.TestCase):
    def test_amplitude(self):
        ticks = np.array([3,8,16,18,-7,-4,-1,0,15000,-17000,30,-22,0,18])
        flag = (ticks>0).astype(int)
        flag[10:13] = [-1,1,1]
        missing = np.zeros(len(ticks),bool)
        missing[-1] = True
        stats = a.amplitude(ticks*1e-5,flag,missing)
        self.assertEqual([stats[k] for k in ("rising","falling","flat","dropped")],[4,3,1,6])
        up,down = np.array([3,8,16,18]),np.array([7,4,1])
        mean = lambda u:np.minimum(u,np.quantile(u,.9)).mean()*1e-5
        self.assertAlmostEqual(stats["A"],np.log(np.sqrt(mean(up)*mean(down))))
        with self.assertRaises(ValueError):
            a.amplitude(np.zeros(7),np.zeros(7),np.zeros(7))
        with self.assertRaises(ValueError):
            a.snapshot(pd.DataFrame(columns=[*a.RAW,"label"]))

    def test_projection_matches_ridge(self):
        frame,y = sample()
        train,test = frame.iloc[:99],frame.iloc[100:]
        model = a.fit_prefix(100,train,y.iloc[:99])
        pred = model.predict(test)
        for full in (False,True):
            x,t = train[a.B].to_numpy(),test[a.B].to_numpy()
            if full:
                x = np.column_stack([x,a.ranks(train,model.reference)])
                t = np.column_stack([t,a.ranks(test,model.reference)])
            q = np.column_stack([np.ones(len(x)),x])
            load = np.linalg.lstsq(q,train.A,rcond=None)[0]
            r = train.A.to_numpy()-q@load
            u = test.A.to_numpy()-load[0]-t@load[1:]
            z = np.column_stack([x,r])
            zt = np.column_stack([t,u])
            sd = z.std(axis=0)
            other = Ridge(alpha=len(x)).fit(z/sd,y.iloc[:99]).predict(zt/sd)
            np.testing.assert_allclose(pred["BZA" if full else "BA"],other,rtol=0,atol=1e-11)
            np.testing.assert_allclose(pred["v" if full else "u"],u,rtol=0,atol=1e-11)

    def test_unique_part_invariant(self):
        x,y = sample()
        first = a.fit_prefix(100,x.iloc[:99],y.iloc[:99])
        pred = first.predict(x.iloc[100:])
        changed = x.copy()
        changed["A"] += 2*a.ranks(x,first.reference)[:,0]+4*x.breadth-3*x.flat_share
        second = a.fit_prefix(100,changed.iloc[:99],y.iloc[:99])
        other = second.predict(changed.iloc[100:])
        np.testing.assert_allclose(pred[["v","dv","shift"]],other[["v","dv","shift"]],atol=1e-11)
        self.assertGreater(np.max(abs(pred.du-other.du)),1e-4)

    def test_time_and_isolation(self):
        x,y = sample()
        model = a.fit_prefix(100,x.iloc[:99],y.iloc[:99])
        pred = model.predict(x.loc[100:])
        for day in (100,104,124):
            np.testing.assert_allclose(pred.loc[day],model.predict(x.loc[[day]]).iloc[0],atol=1e-12)
        for bad in [x.iloc[:100],x.iloc[1:100],x.iloc[:99].assign(label=y)]:
            with self.assertRaises(ValueError):
                a.fit_prefix(100,bad,y.reindex(bad.index))
        for bad in [x.loc[99:],x.loc[100:].assign(label=y),x.loc[100:].iloc[::-1]]:
            with self.assertRaises(ValueError):
                model.predict(bad)
        with self.assertRaises(ValueError):
            a.history("unknown")

    def test_signs_and_centers(self):
        delta = a.adjustment([.6,.01,-.07,0])
        np.testing.assert_allclose(delta,[.08,.02,-.08,0])
        fake = review.signed_null(np.random.default_rng(a.SEED),delta)
        np.testing.assert_array_equal(abs(fake),np.broadcast_to(abs(delta),fake.shape))
        dates = np.repeat([15,16,17,18],4)
        values = np.arange(16)/20
        table = pd.DataFrame(dict(shift=delta),index=[15,16,17,18])
        score = a.apply_shift(dates,values,table)
        eq = lambda v:v-v.mean(axis=1,keepdims=True)
        np.testing.assert_allclose(eq(values.reshape(-1,4)),eq(score.reshape(-1,4)),atol=1e-12)
        for bad in [table.assign(label=1),table.iloc[1:],table.assign(shift=.09)]:
            with self.assertRaises(ValueError):
                a.apply_shift(dates,values,bad)

    def test_direction_changes(self):
        truth = np.array([.3,.4,.7,.9])
        base = np.array([-.2,.1,-.5,.7])
        new = np.array([.1,-.2,.3,.5])
        info = review.direction(new,truth,base)
        self.assertEqual([info[k] for k in ["correct","fixed","harmed"]],[3,2,1])

    def test_complete_window(self):
        x,y = sample()
        model = a.fit_prefix(100,x.iloc[:99],y.iloc[:99])
        pred = model.predict(x.loc[100:])
        rng = np.random.default_rng(1)
        truth = rng.integers(0,2,(25,40))
        truth[:,0],truth[:,1] = 0,1
        dates = np.repeat(pred.index,40)
        base = rng.normal(size=len(dates))
        rate = pd.Series(truth.mean(axis=1),index=pred.index)
        rows,_,_ = review.outcomes("synthetic",100,dates,truth.ravel(),base,pred,rate)
        frame = pd.DataFrame(rows).set_index("model")
        self.assertEqual(frame.loc[review.MAIN,"gain_daily"],0)
        self.assertAlmostEqual(frame.loc["BZA","daily"],.5)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main()
