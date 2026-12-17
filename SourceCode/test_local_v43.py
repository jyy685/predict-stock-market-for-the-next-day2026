"""Checks for V43. Run after building the Train caches, from the project root."""
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

import local_v43 as g
from strategy_v43 import tail_gap, design
from evaluate_v43 import ridge


def simple(lag,w):
    """Slow alternative implementation. w has a zero at the recipient."""
    out = []
    for i in range(4):
        groups = []
        for start in (1,0):
            use = (lag[:,i]>=0)&(lag[:,i+1]==start)
            mass = w[use].sum()
            if mass==0:
                break
            groups.append((np.average(lag[use,i],weights=w[use]),mass))
        if len(groups)==2:
            (p,a),(q,b) = groups
            out.append((p-q,2/(1/a+1/b)))
        else:
            out.append((0.,0.))
    return np.array(out)


class Check(unittest.TestCase):
    def test_direction_and_missing(self):
        lag = np.array([[1,1,0,1,1],[0,0,1,0,0],[-1,0,1,0,0],[1,-1,0,0,0]])
        counts = g.transitions(lag)
        self.assertEqual(counts[2,0].sum(),0)
        self.assertEqual(counts[3,1].sum(),0)
        d,h = g.rates(counts.sum(axis=0))
        np.testing.assert_array_equal(d[:2],[1,-1])
        self.assertEqual(h[0],1)

    def test_relabel_and_exclude_ego(self):
        rng = np.random.default_rng(79)
        lag = rng.integers(0,2,(40,5))
        edge = np.triu(rng.random((40,40)),1)
        graph = csr_matrix(edge+edge.T)
        perm = np.stack([np.arange(40),rng.permutation(40)])
        def get(z):
            counts = g.transitions(z)
            ref = g.rates(counts.sum(axis=0)-counts)[0]
            return g.local(graph,counts,ref,perm)[0]
        before = get(lag)
        updated = lag.copy()
        updated[3] = 1-updated[3]
        np.testing.assert_allclose(before[3],get(updated)[3],atol=1e-12)
        p = np.argsort(perm[1])
        counts = g.transitions(lag)
        ref = g.rates(counts.sum(axis=0)-counts)[0]
        alt,_ = g.local(graph[p][:,p],counts,ref,perm[:1])
        np.testing.assert_allclose(alt[:,0],before[:,1],atol=1e-12)

    def test_tied_quintile(self):
        valid = np.ones((10,1),bool)
        success = np.array([0,0,1,0,0,0,0,1,1,1.])
        self.assertAlmostEqual(tail_gap(np.zeros((10,1)),valid,success)[0],0)
        score = np.array([0]*3+[1]*4+[2]*3)[:,None]
        self.assertAlmostEqual(tail_gap(score,valid,success)[0],2/3)

    def test_train_cutoff(self):
        rng = np.random.default_rng(20)
        xx = np.broadcast_to(np.eye(6),(250,2,6,6)).copy()
        xy = rng.normal(size=(250,2,6))
        before = ridge(xx,xy,100)
        xx[99:] = 1e9
        xy[99:] = -1e5
        np.testing.assert_array_equal(before,ridge(xx,xy,100))

    def test_real_snapshot(self):
        rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
        panel = pq.ParquetFile("Train.parquet")
        for t in (0,101,249):
            df = panel.read_row_group(t,columns=g.FIELDS).to_pandas().sort_values("Stk_enc")
            lag = df[g.LAGS].to_numpy()
            n = len(df)
            with np.load(g.CACHE/f"day{t}.npz") as f:
                z, ok, ref, ctrl = f["delta"],f["usable"],f["market"],f["control"]
                np.testing.assert_array_equal(f["stk"],df.Stk_enc)
            with np.load(g.CACHE/f"x{t}.npz") as f:
                x = f["x"]
                np.testing.assert_allclose(x[:,0],design(ctrl,z[:,:1].astype(float),ok[:,:1])[:,0],atol=1e-6)
                self.assertFalse(x[ctrl[:,1]==0].any())
                for j in range(3):
                    self.assertFalse(x[ok[:,0,j]==0,0,j].any())
            edges = list(g.read_edges(rel,t,pd.Index(df.Stk_enc)))
            for j,(a,b,wt) in enumerate([edges[0],edges[2],edges[1]]):
                for i in (0,n//3,n-1):
                    w = np.ones(n)
                    w[i] = 0
                    market = simple(lag,w)[:,0]
                    self.assertAlmostEqual(ref[i],market.mean(),places=10)
                    w[:] = 0
                    src = (a==i)&((wt>=2) if j==2 else True)
                    w[b[src]] = 1 if j==0 else np.log1p(wt[src].astype(float))
                    self.assertEqual(w[i],0)
                    d,h = simple(lag,w).T
                    diff = (d-market)*h/(h+5)
                    self.assertEqual(ok[i,0,j],(h>0).sum())
                    np.testing.assert_allclose(z[i,0,j],[diff[0],diff[1:].mean()],atol=1e-7)

    def test_result_consistency(self):
        folds = pd.read_csv(g.OUT/"folds.csv")
        main = folds[folds.period.isin(["100","150","200"])]
        summary = pd.read_csv(g.OUT/"summary.csv").set_index("model")
        self.assertEqual(len(main),12)
        self.assertEqual(len(pd.read_csv(g.OUT/"null.csv")),4*3*g.REPS)
        self.assertEqual(pd.read_csv(g.OUT/"coverage_Train.csv").n.sum(),794935)
        for metric in ("pooled","daily","sparse12"):
            for name,z in main.groupby("model"):
                diff = z[metric]-z["base_"+metric]
                self.assertAlmostEqual(diff.mean(),summary.loc[name,"d_"+metric],places=10)


if __name__=="__main__":
    unittest.main(verbosity=2)
