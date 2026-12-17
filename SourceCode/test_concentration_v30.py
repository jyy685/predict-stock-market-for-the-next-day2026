"""Synthetic unit tests for V30. Run from the repository root."""
from io import BytesIO
from itertools import combinations
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import concentration_v30 as c
import evaluate_v30 as review
import market_evaluation as ev


def panel():
    ticks = np.array([112,103,-40,-77,208,325,-100,-101,0,0,15000,-15000,21,-33,0,22,0])
    flags = (ticks>0).astype(float)
    flags[12:16] = [.5,1,1,0]
    missing = np.zeros_like(ticks)
    missing[-1] = 1
    return pd.DataFrame(dict(v_ret=ticks*1e-5,v_missing=missing,v_lag=flags))


def sample():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(95,len(c.INPUT))),columns=c.INPUT)
    y = pd.Series(rng.uniform(size=len(x)))
    return x,y


class Tests(unittest.TestCase):
    def test_distinct_pairs(self):
        for x in [np.array([1.,1.]), np.array([.001,.002,.003,.003,.004,.02,.03,.14])]:
            m,g,minimum,q = c.side(x)
            v = np.minimum(x,np.quantile(x,.9))
            a,b = np.array(list(combinations(v,2))).T
            self.assertAlmostEqual(q,np.quantile(x,.9))
            self.assertAlmostEqual(g,np.mean(abs(a-b))/(2*v.mean()))
            self.assertAlmostEqual(minimum,np.mean(np.minimum(a,b)))
            self.assertAlmostEqual(m,v.mean())
        with self.assertRaises(ValueError):
            c.side([1.])

    def test_signed_invariants(self):
        p, n = np.array([.001,.004,.02,.03]), np.array([.005,.006,.007,.008,.009,.01])
        raw, swap = c.contrasts(p,n), c.contrasts(n,p)
        self.assertAlmostEqual(raw["C"],-swap["C"])
        self.assertAlmostEqual(raw["S"],-swap["S"])
        self.assertLess(raw["C"],0)
        a,b = c.shuffled(p,n,6)
        np.testing.assert_array_equal(np.sort(np.column_stack([a,b]),axis=1),
                                      np.tile(np.sort(np.r_[p,n]),(6,1)))
        fake = c.contrasts(a,b)
        restored = c.contrasts(a*(raw["mean_up"]/fake["mean_up"])[:,None],
                               b*(raw["mean_down"]/fake["mean_down"])[:,None])
        np.testing.assert_allclose(restored["C"],fake["C"],atol=1e-12)
        np.testing.assert_allclose(restored["S"],raw["S"],atol=1e-12)

    def test_accounting_and_order(self):
        frame = panel()
        a, p = c.snapshot(frame,5)
        b, q = c.snapshot(frame.iloc[::-1],5)
        np.testing.assert_allclose(list(a.values()),list(b.values()),rtol=0,atol=1e-14)
        np.testing.assert_array_equal(p,q)
        self.assertEqual([a[k] for k in ("rising","falling","flat","missing","unknown","clipped","inconsistent")],
                         [4,4,2,1,1,2,3])
        for bad in [frame.assign(label=0), frame.assign(v_ret=.000002), frame.assign(v_lag=2)]:
            with self.assertRaises(ValueError):
                c.snapshot(bad)

    def test_time_boundary(self):
        x,y = sample()
        train = (x.iloc[:69], y.iloc[:69])
        model = c.fit_prefix(70,*train)
        actual = model.predict(x.iloc[70:])
        for day in [70,72,94]:
            np.testing.assert_allclose(actual.loc[day],model.predict(x.loc[[day]]).iloc[0],atol=1e-12)
        with self.assertRaises(ValueError):
            c.fit_prefix(70,x.iloc[:70],y.iloc[:70])
        with self.assertRaises(ValueError):
            c.fit_prefix(70,x.iloc[1:70],y.iloc[1:70])
        with self.assertRaises(ValueError):
            model.predict(x.iloc[69:])
        with self.assertRaises(ValueError):
            model.predict(x.iloc[70:].assign(label=y))
        with self.assertRaises(ValueError):
            c.history("unknown")

    def test_partialling(self):
        x,y = sample()
        f = lambda u:c.fit_prefix(70,u.iloc[:69],y.iloc[:69]).predict(u.iloc[70:])
        a = f(x)
        b = f(x.assign(C=x.C*11+4*x.A-17*x.S+2*x.breadth-4))
        np.testing.assert_allclose(a,b,atol=1e-10)
        d = f(x.assign(C=x.C.to_numpy()[::-1]))
        np.testing.assert_allclose(a[["B","BA","BAS","dS"]],d[["B","BA","BAS","dS"]],atol=1e-12)
        np.testing.assert_allclose(a.BASC-a.BAS,a.dC,atol=1e-12)
        np.testing.assert_allclose(a.BAS-a.BA,a.dS,atol=1e-12)

    def test_assignment(self):
        x = pd.DataFrame(0.,index=np.arange(5),columns=c.INPUT)
        x["breadth"] = [.42,.48,.44,.39,.90]
        z = pd.Series([1,1,-1,-1,1])
        m = c.matched_dates(x,z,"C")
        self.assertEqual({(row["high"],row["low"]) for row in m},{(0,3),(1,2)})
        x.loc[3,"S"] = .25
        self.assertEqual(len(c.matched_dates(x,z,"C")),1)
        self.assertEqual(len(c.matched_dates(x,z,"S")),2)
        self.assertEqual(c.matched_dates(x,z*0,"S"),[])

    def test_block_scores(self):
        levels = np.array([.4,.2,.4,.6])
        counts = np.array([4,4,4,4])
        y = np.array([1,1,1,0, 0,0,1,1, 1,0,0,0, 1,1,1,0])
        p = y.reshape(-1,4).sum(axis=1)
        wins = review.market_wins(levels,np.outer(p,counts-p))
        exact = ev.compare_matrix(y,np.repeat(levels,counts),np.r_[0,counts.cumsum()])
        np.testing.assert_array_equal(wins,exact)
        np.testing.assert_allclose(c.shift([.08,-.09,0,.003]),[.08,-.08,0,.006])

    def test_mixed_prefix(self):
        data = BytesIO()
        np.savez_compressed(data,value=np.arange(30))
        with ZipFile(data) as f:
            np.testing.assert_array_equal(review.read_prefix(f,"value",12,True),np.arange(12))
            with self.assertRaises(ValueError):
                review.read_prefix(f,"value",12)
            with self.assertRaises(ValueError):
                review.read_prefix(f,"value",31,True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        unittest.main()
