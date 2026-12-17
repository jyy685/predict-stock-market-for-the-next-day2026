"""Unit checks plus audits against original course panels and saved scores."""
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import rankdata

from net_v42 import Model,VARIANTS,EXTRA,loss
from full_v42 import Complete
import snapshots_v42 as s
import evaluate_v42 as v

torch.set_num_threads(2)


def tiny():
    torch.manual_seed(88)
    rng = np.random.default_rng(97)
    x = torch.randn(2,10,352)
    edge = np.full((2,10,3,8),-1,dtype=np.int16)
    weight = np.zeros_like(edge,dtype=np.float32)
    graph = []
    for r in range(3):
        i,j = np.nonzero(np.triu(rng.random((8,8))<.4,1))
        w = rng.integers(1,32,len(i))
        i,j,w = np.r_[i,j],np.r_[j,i],np.tile(w,2)
        graph.append((i,j,w))
        for a in range(8):
            dest = j[i==a]
            edge[:,a,r,:len(dest)] = dest
            weight[:,a,r,:len(dest)] = np.log1p(w[i==a])
    mask = torch.ones(2,10,dtype=torch.bool)
    mask[:,9] = False
    p = torch.arange(10)[None,None].expand(2,2,10).clone()
    p[:,:,0],p[:,:,1] = 1,0
    return (x,mask,torch.tensor(edge),torch.tensor(weight),p),Complete(graph,"cpu")


class GraphTest(unittest.TestCase):
    def test_full_vs_enumerated(self):
        inputs,complete = tiny()
        one = [a[:1] for a in inputs]
        for name in ["B","C","D","E","F","G","H","E_deep"]:
            model = Model(name).eval()
            out,gate = model(*one)
            check,checkgate = model(*one,full=complete)
            torch.testing.assert_close(out,check,atol=1e-6,rtol=1e-5)
            if gate is not None:
                torch.testing.assert_close(gate,checkgate,atol=1e-6,rtol=1e-5)
                torch.testing.assert_close(gate.sum(1),torch.ones(10))
                self.assertEqual(gate[8,0].item(),1.)

    def test_dates_and_padding(self):
        (x,mask,edge,wt,perm),_ = tiny()
        for name in [*VARIANTS,*EXTRA]:
            model = Model(name).eval()
            p,_ = model(x,mask,edge,wt,perm)
            modified = x.clone()
            modified[1] *= 100
            modified[0,9] = 100
            q,_ = model(modified,mask,edge,wt,perm)
            torch.testing.assert_close(p[0],q[0])
            self.assertEqual(p[0,9],0.)

    def test_modes_and_gradients(self):
        inputs,_ = tiny()
        for name in [*VARIANTS,*EXTRA]:
            model = Model(name)
            output,_ = model(*inputs)
            y = torch.randint(0,2,(2,10))
            y[:,9] = -1
            err = loss(output,y,model.loss_type)
            err.backward()
            self.assertTrue(torch.isfinite(err))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            self.assertGreater(model.fast.weight.grad.abs().sum(),0)
            if name=="G_constant":
                torch.testing.assert_close(output[:,:9].std(1,unbiased=False),
                                           torch.nn.functional.softplus(model.width.bias).expand(2))

    def test_archives(self):
        keys,mask = v.read()
        for name in [*VARIANTS,*EXTRA]:
            for origin in [100,150,200,250]:
                for seed in v.SEEDS:
                    path = s.STORE/f"{name}_{origin}_{seed}"
                    self.assertTrue(path.with_suffix(".pt").exists())
                    with np.load(path.with_suffix(".npz")) as a:
                        self.assertEqual(a["fit_max"].item(),origin-2)
                        self.assertEqual(a["loss"].shape,(4,))
                        self.assertTrue(np.isfinite(a["scores"]).all())
                        self.assertEqual(int(np.sum(a["scores"][~mask[origin:origin+len(a['scores'])]]!=0)),0)
        assert len(keys)==874839

    def test_edge_samples_and_identity(self):
        cache = s.files()
        raw = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
        for t in [0,56,200,249,250,274]:
            name = "Train" if t<250 else "Validation"
            day = pq.ParquetFile(name+".parquet").read_row_group(t%250).to_pandas().sort_values("Stk_enc")
            n = len(day)
            self.assertTrue(day.date_enc.eq(t).all())
            np.testing.assert_array_equal(day[s.FEATURES].to_numpy().clip(-6,6),cache["features"][t,:n,:342])
            np.testing.assert_array_equal(day.label,cache["target"][t,:n])
            size = np.floor(5*(rankdata(day.feature012)-.5)/n)
            for p in cache["perm"][t,:,:n]:
                np.testing.assert_array_equal(np.sort(p),np.arange(n))
                np.testing.assert_array_equal(size[p],size)
            for r,(i,j,w) in enumerate(s.read_edges(raw,t,pd.Index(day.Stk_enc))):
                ref = np.zeros((n,n),np.float32)
                ref[i,j] = w
                if r==0:
                    p = cache["perm"][t,0,:n]
                    np.testing.assert_array_equal(ref,ref[p][:,p])
                links = cache["edges"][t,:n,r]
                np.testing.assert_array_equal((links>=0).sum(1),np.bincount(i,minlength=n).clip(max=s.K))
                ordered = np.sort(links,axis=1)
                self.assertFalse(((ordered[:,:-1]==ordered[:,1:])&(ordered[:,1:]>=0)).any())
                a,k = np.where(links>=0)
                self.assertFalse((a==links[a,k]).any())
                raw_w = ref[a,links[a,k]]
                self.assertTrue((raw_w>0).all())
                np.testing.assert_allclose(np.log1p(raw_w),cache["weights"][t,a,r,k],atol=.002,rtol=.001)

    def test_recompute(self):
        keys,mask = v.read()
        scores = pd.read_csv(s.OUT/"folds.csv")
        old = pd.read_csv("Results/V21/folds.csv")
        for period,(o,lo,hi) in v.ORIGINS.items():
            d,y,baseline = v.aligned(period,o,lo,hi,keys)
            for name in ["G","V21","E","A","G_joint"]:
                row = scores[(scores.period==period)&(scores.model==name)].iloc[0]
                pred = v.predictions(name,o,lo,hi,mask).mean(0) if name!="V21" else baseline
                def rank_auc(target,score):
                    num = target.sum()
                    return (target@rankdata(score)-num*(num+1)/2)/num/(len(target)-num)
                self.assertAlmostEqual(row.pooled,rank_auc(y,pred),places=9)
                a = [rank_auc(y[d%12==p],pred[d%12==p]) for p in range(12)]
                self.assertAlmostEqual(row.sparse12,np.mean(a),places=9)
                if name=="V21" and period in v.MAIN:
                    np.testing.assert_allclose(old[(old.period==period)&(old.model=="V21")].auc,row.pooled,atol=1e-9)
        hist = pd.read_csv(s.OUT/"windows.csv")
        self.assertEqual(len(hist),227)
        self.assertEqual(hist.iloc[-1].days_positive,21)


if __name__=="__main__":
    unittest.main(verbosity=2)
