"""Checks for Dec 16 Train experiments. Run from the project directory."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import uncertainty_v44 as u
import cells_v45 as a
import conditional_v46 as b
import peer_price_v38 as p
from evaluate_v38 import resample


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1216)

    def test_blocks(self):
        for n in [74,99,199]:
            w = u.bootstrap(n,5,12)
            self.assertEqual(w.shape,(384,n))
            np.testing.assert_array_equal(w.sum(1),np.full(384,n))
            np.testing.assert_array_equal(w,u.bootstrap(n,5,12))
        z = resample(50,12)
        np.testing.assert_array_equal(z.sum(1),np.full(3000,50))

    def test_v44_independent_day(self):
        x = pd.DataFrame(self.rng.normal(size=(25,len(u.COLS))),columns=u.COLS)
        y = pd.Series(self.rng.random(19))
        p1 = u.forecasts(20,x.iloc[:19],y,x.iloc[20:])
        p2 = u.forecasts(20,x.iloc[:19],y,x.iloc[22:23])
        np.testing.assert_allclose(p1.loc[22],p2.loc[22],atol=1e-10)
        with self.assertRaises(AssertionError):
            u.forecasts(20,x.iloc[:19],y,x.iloc[19:])
        with self.assertRaises(ValueError):
            u.forecasts(20,x.iloc[:19],y,x.iloc[20:].assign(label=1))

    def test_order_loss(self):
        np.testing.assert_array_equal(u.loss([1.,2.,3.],[0.,.3,.5]),0)
        np.testing.assert_allclose(u.loss([3.,2.,1.],[0.,.3,.5]),[.4,.25,.35])
        np.testing.assert_allclose(u.loss([1.,1.],[0.,.4]),[.2,.2])

    def test_cells(self):
        features = self.rng.normal(size=(100,10))
        obs = a.encode(features)
        np.testing.assert_array_equal(a.encode(features[::-1])[::-1],obs)
        y = self.rng.integers(0,2,len(obs))
        w,rate = a.cell_counts(obs,y)
        for j in [0,12,44]:
            mask = obs[:,j]==obs[0,j]
            k = 16*j+int(obs[0,j])
            self.assertAlmostEqual(rate[k],y[mask].mean())
            self.assertAlmostEqual(w[k],min(1,mask.sum()/30))
        self.assertEqual(w.shape,(720,))
        self.assertAlmostEqual(a.lookup(rate,obs)[0],np.mean([
            y[obs[:,j]==obs[0,j]].mean() for j in range(45)]))

    def test_no_future(self):
        x = pd.DataFrame(self.rng.normal(size=(30,len(a.CONTEXT))),columns=a.CONTEXT)
        w = self.rng.uniform(.1,1,size=(30,720))
        y = self.rng.random((30,720))
        ref = a.fit_window(21,x.iloc[21:25],x,w,y)
        y[20:] = 0
        x.iloc[22:] = 1e4
        alt = a.fit_window(21,x.iloc[21:22],x,w,y)
        for name in a.NAMES:
            np.testing.assert_allclose(ref[name][0],alt[name][0],atol=1e-10)
        with self.assertRaises(ValueError):
            a.fit_window(21,x.iloc[20:],x,w,y)

    def test_direction_missing(self):
        codes = b.encode(self.rng.normal(size=(3,10)))
        flag = np.array([0,1,-1])
        p = np.tile(np.repeat([.2,.6],10),90)
        np.testing.assert_allclose(b.lookup(p,codes,flag),[.2,.6,.4])
        w,y = b.counts(codes,flag,np.array([0.,1.,1.]))
        self.assertAlmostEqual(w.sum(),180/30)
        self.assertAlmostEqual(y.sum(),90)

    def test_v46_context(self):
        x = pd.DataFrame(self.rng.normal(size=(29,len(a.CONTEXT))),columns=a.CONTEXT)
        f = pd.DataFrame(self.rng.random(size=(29,len(b.B)+len(b.Z)+3)),columns=[*b.B,*b.Z,"A","T","R"])
        w = self.rng.random((29,1800))
        y = self.rng.random((29,1800))
        out = b.fit(21,21,28,x,f,w,y)
        f.iloc[22:] = 2.
        y[20:] = 1.
        sub = b.fit(21,21,21,x,f,w,y)
        for name in b.NAMES:
            np.testing.assert_allclose(out[name][0],sub[name][0],atol=1e-10)

    def test_peer(self):
        old = self.rng.normal(size=120)
        val = p.combine(self.rng.normal(size=120),self.rng.normal(size=(5,120)),1.,old)
        for k in ("increment","full","price","opposite",*p.FAKE_I,*p.FAKE_F):
            self.assertAlmostEqual(val[k].mean(),old.mean())
            self.assertAlmostEqual(val[k].std(),old.std())

    def test_reconcile(self):
        for version in ("V44","V45","V46","V38"):
            root = Path("Results")/version
            folds = pd.read_csv(root/"folds.csv")
            summary = pd.read_csv(root/"summary.csv")
            part = folds[folds.period.isin(["100","150","200"])]
            for row in summary.itertuples():
                d = part[part.model==row.model]
                self.assertEqual(len(d),3)
                for key in ("gain_pooled","gain_sparse12"):
                    self.assertAlmostEqual(d[key].mean(),getattr(row,key),places=10)
                if version!="V38":
                    self.assertAlmostEqual((d.pooled-d.gain_pooled).mean(),.560383112165,places=9)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
