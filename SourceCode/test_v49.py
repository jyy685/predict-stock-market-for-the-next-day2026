"""Checks of the V47-V49 pipeline, including independence of calendar dates."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits
import shared_v47 as data
import reaction_v47 as r
import bayes_v48 as g
import set_v49 as s


class Review(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1216)
        torch.manual_seed(5)

    def test_partition(self):
        a = self.rng.normal(size=(117,17))
        real,fake = r.partition(a,10)
        self.assertEqual(real.shape,(117,136))
        np.testing.assert_array_equal(data.v.encode(a[:,:10]),real[:,r.BASE])
        np.testing.assert_array_equal(real[:,r.BASE],fake[:,r.BASE])
        self.assertFalse(np.array_equal(real,fake))

    def test_moments(self):
        raw = self.rng.normal(size=(150,17))
        code = r.partition(raw,9)[0][:,r.BASE]
        x = self.rng.normal(size=(150,7))
        y = self.rng.integers(0,2,150)
        xx,xy = r.centered(code,x,y)
        for j in [0,3,44]:
            use = code[:,j]==code[3,j]
            k = 16*j+int(code[3,j])
            z = x[use]-x[use].mean(0)
            np.testing.assert_allclose(xx[k],z.T@z/max(use.sum(),30),atol=1e-12)
            np.testing.assert_allclose(xy[k],z.T@y[use]/max(use.sum(),30),atol=1e-12)
        level = self.rng.uniform(.15,.8,720)
        beta = self.rng.normal(size=(720,7))*.001
        scores = r.adjusted(level,beta,code,x)
        self.assertAlmostEqual(scores.mean(),data.v.lookup(level,code).mean(),places=10)

    def test_cutoff(self):
        a = self.rng.normal(size=(20,17))
        ctx = pd.DataFrame(a[:,:7],columns=data.v.CONTEXT)
        with self.assertRaises(AssertionError):
            data.v.context(ctx.iloc[:10],ctx.iloc[10:])
        with self.assertRaises(AssertionError):
            data.v.context(ctx.iloc[:10].assign(label=1),ctx.iloc[12:])

    def test_gaussian(self):
        x = self.rng.normal(size=(80,5))
        y = self.rng.integers(0,2,len(x))
        days = np.repeat(np.arange(3),[13,24,43])
        for q in [False,True]:
            model = g.fit(x,y,days,q)
            rates = [np.mean([np.mean(y[days==t]==k) for t in range(3)]) for k in [0,1]]
            log = []
            for (mu,inv,_),p in zip(model,rates):
                l = np.linalg.inv(inv)
                log.append(multivariate_normal.logpdf(x,mean=mu,cov=l@l.T)+np.log(p))
            np.testing.assert_allclose(g.posterior(model,x),expit(log[1]-log[0]),atol=1e-10)
            np.testing.assert_allclose(g.posterior(model,x),1-g.posterior(g.fit(x,1-y,days,q),x),atol=1e-10)

    def test_equivariance_and_mask(self):
        x = torch.randn(2,90,52)
        bg = torch.randn(2,4)
        mask = torch.ones((2,90),dtype=torch.bool)
        mask[:,80:] = False
        net = s.StockSet(True,True).eval()
        base = net(x,bg,mask)
        order = torch.randperm(90)
        torch.testing.assert_close(base[:,order],net(x[:,order],bg,mask[:,order]))
        x[:,80:] = 1000.
        x[1] = 500.
        torch.testing.assert_close(base[0,:80],net(x,bg,mask)[0,:80])
        torch.testing.assert_close(base[:1,:80],net(x[:1,:80],bg[:1],mask[:1,:80]))

    def test_attention_path(self):
        x = torch.randn(1,60,52)
        mask = torch.ones((1,60),dtype=torch.bool)
        bg = torch.randn(1,4)
        for enabled in [False,True]:
            net = s.StockSet(enabled,False)
            a = net(x,bg,mask)
            z = x.clone()
            z[:,20:]+=1.
            b = net(z,bg,mask)
            self.assertEqual(bool((a[:,:20]-b[:,:20]).abs().max()>1e-6),enabled)
            target = (torch.arange(60)%2).float()[None,:]
            s.loss(a,target,mask).backward()
            self.assertTrue(torch.isfinite(net.output.weight.grad).all())

    def test_results(self):
        history = pd.read_csv(s.OUT/"training.csv")
        self.assertEqual(len(history),48)
        self.assertTrue((history.origin-2==history.fit_end).all())
        self.assertFalse(history.duplicated(["origin","mode","seed"]).any())
        self.assertTrue(np.isfinite(history.filter(like="loss").to_numpy()).all())
        for version in [47,48,49]:
            root = Path(f"Results/V{version}")
            folds = pd.read_csv(root/"compared.csv")
            self.assertEqual(len(folds),28)
            self.assertEqual(folds.train_end.max(),198)
            main = folds[folds.period.isin(["100","150","200"])]
            for row in pd.read_csv(root/"summary.csv").itertuples():
                part = main[main.model==row.model]
                self.assertEqual(len(part),3)
                self.assertAlmostEqual(row.pooled,part.pooled.mean(),places=10)
                self.assertAlmostEqual(row.pooled-row.gain_pooled,.560383112165,places=9)
                self.assertAlmostEqual(row.daily-part.vs45_daily.mean(),.527674051412,places=9)


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
