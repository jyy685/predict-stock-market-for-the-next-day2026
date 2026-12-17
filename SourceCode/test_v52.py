"""Regression and temporal isolation checks for V50 through V52 (after fitting)."""
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from scipy.special import expit
import formula_v50 as f
from regime_v51 import Transfer
from transfer_v52 import CACHE, OUT, NAMES, ORIGINS, offsets, v


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys,cls.x,cls.y,cls.n = f.inputs()

    def test_pair_mass_with_ties(self):
        n = np.array([2,4,5,1])
        up = np.array([0,3,1,1])
        s = np.array([[2,2,-1,4],[1,1,1,1],[0,3,-1,-1]])
        y = np.concatenate([np.arange(a)<b for a,b in zip(n,up)])
        expected = [roc_auc_score(y,np.repeat(row,n)) for row in s]
        np.testing.assert_allclose(f.auc_from_ranks(f.weighted_ranks(s,n),up/n,n)[0],expected)

    def test_dictionary_and_boundaries(self):
        fit,obs = self.x.iloc[:74],self.x.iloc[75:77]
        labels,s = f.library(f.atoms(fit,obs))
        self.assertEqual((len(set(labels)),s.shape),(3640,(7281,2)))
        with self.assertRaises(ValueError):
            f.atoms(fit,obs.assign(label=0))
        with self.assertRaises(ValueError):
            f.atoms(fit.iloc[1:],obs)
        with self.assertRaises(ValueError):
            f.Search(self.x,self.y,self.n).select(59)

    def test_prefix_isolation(self):
        origin = 125
        t = Transfer(f.Search(self.x,self.y,self.n))
        x,y,n = self.x.copy(),self.y.copy(),self.n.copy()
        x.iloc[origin-1:] *= -1
        y[origin-1:] = 1-y[origin-1:]
        n[origin-1:] *= 2
        changed = Transfer(f.Search(x,y,n))
        self.assertEqual(t.s.select(origin),changed.s.select(origin))
        for a,b in zip(t.learn(origin),changed.learn(origin)):
            np.testing.assert_array_equal(a,b)
        q = self.x.loc[125:174]
        pd.testing.assert_frame_equal(t.predict(origin,q),changed.predict(origin,q))

    def test_snapshot_independence(self):
        t = Transfer(f.Search(self.x,self.y,self.n))
        day = self.x[v.CONTEXT]
        _,full = offsets(t,75,75,124,day)
        _,one = offsets(t,75,89,89,day)
        for name in NAMES:
            np.testing.assert_allclose(full[name][74+14],one[name][-1],atol=1e-12)
        np.testing.assert_array_equal(full["original"],0.)
        with self.assertRaises(AssertionError):
            offsets(t,75,74,75,day)

    def test_audit(self):
        a = pd.read_csv(f.OUT/"search_audit.csv")
        null = pd.read_csv(f.OUT/"null.csv")
        self.assertEqual(len(a),6)
        for _,r in a.iterrows():
            q = null[(null.origin==r.origin)&(null.family==r.family)]
            self.assertEqual(q.permutation.nunique(),199)
            self.assertEqual((q.best>=r.criterion).sum(),r.null_ge)
            self.assertEqual((q.gain>=r.improvement).sum(),r.gain_ge)
        hist = pd.read_csv(OUT.parent/"V51"/"inner.csv")
        for period in f.WINDOWS:
            sub = hist[hist.period==period]
            self.assertEqual(sub.date_enc.max(),f.TRAIN[period][0]-2)
            self.assertTrue(sub.date_enc.is_unique and (sub.trained_to<=sub.date_enc-2).all())

    def test_reproduction(self):
        for branch,name,version in [("cells","within",47),("net","set_prior",49)]:
            for period in f.WINDOWS:
                origin,a,b = f.TRAIN[period]
                with np.load(CACHE/branch/f"pred_{origin}_{a}.npz") as pred, np.load(
                        f"outputs/v{version}/scores_{origin}_{a}.npz") as old:
                    np.testing.assert_allclose(pred["original"],old[name],atol=1e-6,rtol=0)
                    self.assertEqual(len(pred["original"]),self.n[a:b+1].sum())
                    self.assertTrue(all(np.isfinite(pred[k]).all() for k in NAMES))

    def test_seeds(self):
        log = pd.read_csv(OUT/"net"/"training.csv")
        self.assertEqual(len(log),48)
        self.assertTrue((log.end==log.origin-2).all())
        self.assertEqual(set(log.origin),set(ORIGINS))
        self.assertTrue(np.isfinite(log[[f"loss_{i+1}" for i in range(6)]]).all().all())
        for period in f.WINDOWS:
            origin,a,_ = f.TRAIN[period]
            with np.load(CACHE/"net"/f"pred_{origin}_{a}.npz") as pred:
                for k in NAMES:
                    self.assertEqual(log[(log.origin==origin)&(log["mode"]==k)].seed.tolist(),[42,117])
                    raw = np.load(CACHE/"net"/f"seeds_{k}_{origin}_{a}.npy")
                    self.assertEqual(raw.shape,(2,len(pred[k])))
                    np.testing.assert_allclose(expit(raw.mean(axis=0)),pred[k],atol=2e-7)

    def test_paired_summary(self):
        diff = pd.read_csv(OUT/"paired.csv")
        for branch in ["cells","net"]:
            old = pd.read_csv(OUT/branch/"summary.csv").set_index("model")
            raw = pd.read_csv(OUT/branch/"folds.csv")
            tab = diff[diff.branch==branch].set_index("model")
            for col in ["pooled","sparse12","daily"]:
                main = raw[raw.period.isin(f.PRIMARY)].groupby("model")[col].mean()
                np.testing.assert_allclose(main[old.index],old[col],atol=1e-10,rtol=0)
                np.testing.assert_allclose(tab[col],main[tab.index]-main.original,atol=1e-10,rtol=0)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
