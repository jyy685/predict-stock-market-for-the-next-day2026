"""Synthetic checks and independent, file-backed V41 integration tests."""
import unittest
from itertools import permutations, product

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

import graph_v41 as g
import evaluate_v41 as v
from degree_v41 import expectation, stratify


class GraphChecks(unittest.TestCase):
    def test_exclude_direct_links_and_unknowns(self):
        # 0 links to 1 and 2, but only 1 is strong. 3 and 4 are its controls.
        # 5 has no quote, 6 is in another industry, 7 is in another size group.
        cell = np.array([0,5,5,5,5,5,0,6])
        valid = np.arange(8)!=5
        x = np.array([0,1,1,0,1,0,0,1],float)[:,None]
        all_links = g.directed(np.array([0,0]),np.array([1,2]))
        known = g.nonneighbors(8,cell,*all_links,valid)
        edge = (np.array([0]), np.array([1]), np.array([2.]))
        values,mass,used = g.contrast(cell,cell//5,valid,edge,known,x)
        self.assertEqual(used,1)
        self.assertEqual(mass[0],2.)
        self.assertAlmostEqual(values[0,0],(1-.5)*2/7)
        self.assertFalse(values[1:].any())

    def test_permutations(self):
        cell = np.repeat(np.arange(3),12)
        up = np.tile([0.,1.,-1.],12)
        draws = g.assign(up,cell,11)
        self.assertTrue(np.all(draws[up<0]==0))
        for k in range(3):
            np.testing.assert_array_equal(draws[cell==k].sum(axis=0),4)
        self.assertTrue(np.any(draws[:,0]!=draws[:,1]))
        code = stratify(cell,np.arange(36)%5,up>=0)
        for k in np.unique(code[up>=0]):
            ix = (code==k)&(up>=0)
            self.assertLessEqual(ix.sum(),8)
            self.assertEqual(len(np.unique(cell[ix])),1)
            self.assertEqual(len(np.unique(np.flatnonzero(ix)%5==0)),1)

    def test_exact_permutation_expectation(self):
        rng = np.random.default_rng(413)
        a = rng.random((7,7))
        w = a+a.T
        np.fill_diagonal(w,0.)
        z = np.array([.2,-.8,.2,-.3,.7,.4,0.])
        block = np.array([0,0,0,1,1,2,2])
        exact = expectation(csr_matrix(w),block,np.arange(7)!=6,z)
        values = []
        for i,j in product(permutations(range(3)),permutations([3,4])):
            u = z[[*i,*j,5,6]]
            values.append(u@w@u)
        self.assertAlmostEqual(exact,np.mean(values))

    def test_training_prefix(self):
        rng = np.random.default_rng(2)
        a,b,t = rng.normal(size=(200,7)),rng.normal(size=(200,4)),rng.random(200)
        base = v.correction(a,b,t,100,np.arange(100,150))
        t[99:] = 0.
        b[150:] = 100
        other = v.correction(a,b,t,100,np.arange(100,150))
        np.testing.assert_allclose(base,other,rtol=0,atol=1e-14)
        self.assertLessEqual(abs(base).max(),.12)

    def test_raw_edge_sums_and_matched_donors(self):
        rel = pq.ParquetFile("Relation.parquet")
        raw = pq.ParquetFile("Train.parquet")
        stats = pd.read_csv(g.OUT/"day_mechanism.csv")
        for day in (0,103,249):
            p = raw.read_row_group(day,columns=g.FIELDS).to_pandas().sort_values("Stk_enc")
            table = rel.read_row_group(day).to_pandas()
            idx = pd.Index(p.Stk_enc)
            i,j = [idx.get_indexer(table[f"Stk_enc{k}"]) for k in (1,2)]
            weight = table.weight.to_numpy(float)
            ind = table.relation.eq("industry").to_numpy(bool)
            n = len(p)
            _,sector = connected_components(csr_matrix((weight[ind],(i[ind],j[ind])),shape=(n,n)),directed=False)
            cell = sector*5+np.floor((rankdata(p.feature012)-.5)*5/n).astype(int)
            up = p.up_lag0.to_numpy(float)
            known = up>=0
            residual = pd.Series(up).where(known)
            e = (residual-residual.groupby(cell).transform("mean")).fillna(0.).to_numpy()
            both = (~ind)&(sector[i]!=sector[j])
            ai,aj = g.directed(i[both],j[both])
            # A binary CSR with all known edges as an independent union check.
            union = csr_matrix((np.ones(len(ai)),(ai,aj)),shape=(n,n)).astype(bool)
            unique = g.nonneighbors(n,cell,*union.nonzero(),known)
            for name in g.LAYERS:
                layer = table.relation.eq("analyst").to_numpy(bool)
                if name=="holder":
                    layer = (~ind)&(~layer)&(weight>=2)
                take = layer & known[i]&known[j]
                w = np.log1p(weight[take])
                observed = np.average(e[i[take]]*e[j[take]],weights=w)/np.mean(e[known]**2)
                stored = stats.loc[(stats.layer==name)&(stats.date_enc==day),"moran"].item()
                self.assertAlmostEqual(observed,stored,places=10)
                edge = i[layer],j[layer],np.log1p(weight[layer])
                result,total,_ = g.contrast(cell,sector,known,edge,unique,up[:,None])
                a,b = g.directed(edge[0],edge[1])
                w = np.tile(edge[2],2)
                for node in np.flatnonzero((total>0)&(up==0))[:12]:
                    # Direct set enumeration, independent of matrix implementation.
                    non = known & ~union.getrow(node).toarray().ravel()
                    eligible = (a==node)&(sector[b]!=sector[node])&known[b]
                    num = den = 0.
                    for target,mass in zip(b[eligible],w[eligible]):
                        pool = up[non&(cell==cell[target])]
                        if len(pool)>=2:
                            num += mass*(up[target]-pool.mean())
                            den += mass
                    self.assertAlmostEqual(total[node],den,places=8)
                    self.assertAlmostEqual(result[node,0],num/(5+den),places=10)

    def test_reconcile_reports(self):
        saved = pd.read_csv(g.OUT/"summary.csv").set_index("model")
        folds = pd.read_csv(g.OUT/"folds.csv")
        primary = folds[folds.period.isin(v.MAIN)]
        old = pd.read_csv("Results/V21/folds.csv")
        for period in v.MAIN:
            base = old.loc[(old.period==period)&(old.model=="V21")]
            self.assertEqual(set(base.reference),{"V12","V19"})
            for old_name,new_name in (("auc","base_pooled"),("fixed12","base_sparse12"),("daily_auc","base_daily")):
                np.testing.assert_allclose(base[old_name],primary.loc[primary.period==period,new_name].iloc[0],
                                           rtol=0,atol=1e-9)
        for m in v.METRICS:
            actual = primary.groupby("model")["d_"+m].mean()
            np.testing.assert_allclose(actual,saved.loc[actual.index,"d_"+m],atol=1e-10)
        extra = pd.read_csv(g.OUT/"stress.csv")
        np.testing.assert_allclose(extra[extra.model=="sync"].pooled,
                                   primary[primary.model=="sync"].d_pooled,atol=1e-10)
        self.assertEqual(len(pd.read_csv(g.OUT/"null.csv")),6*24*3)
        self.assertEqual(len(pd.read_csv(g.OUT/"degree.csv")),500)


if __name__=="__main__":
    unittest.main(verbosity=2)
