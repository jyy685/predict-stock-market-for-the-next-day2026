"""Invariant, archived-data and reproducibility checks for V33. No validation files."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import evaluate_v33 as ev
import volatility_v33 as v


def example(start=0,n=75,stocks=90):
    rng = np.random.default_rng(1500+start)
    days = np.repeat(np.arange(start,start+n),stocks)
    frame = pd.DataFrame(rng.normal(size=(len(days),len(v.FIELDS))).astype(np.float32),columns=v.FIELDS)
    frame["date_enc"] = days
    frame["Stk_enc"] = np.tile(np.arange(stocks),n)
    frame["sample_id"] = np.arange(len(days))+start*stocks
    frame["v_missing"] = 0.
    frame["v_ret"] *= .005+.0002*(days%70)
    return frame


class Partition(unittest.TestCase):
    def test_only_current_valid_return(self):
        frame = example(n=2,stocks=5)
        frame["v_ret"] = [0.,1.,2.,3.,100.,0.,.0001,.0002,.0003,.0004]
        frame.loc[4,"v_missing"] = 1.
        original = frame.copy()
        d = v.dispersion(frame)
        np.testing.assert_allclose(d,[1.5,.0002])
        x = v.scale(frame,d)
        fixed = [k for k in v.FIELDS if k not in v.SCALED]
        pd.testing.assert_frame_equal(x[fixed],original[fixed])
        np.testing.assert_allclose(x[v.SCALED].to_numpy(),frame[v.SCALED].to_numpy()/
                                   np.repeat([1.5,.005],5)[:,None],rtol=2e-7)
        pd.testing.assert_frame_equal(frame,original)

    def test_block_sizes_and_ties(self):
        labels = v.regimes(pd.Series([0.,1.,1.01,2.,5.]),[1.,2.])
        np.testing.assert_array_equal(labels,[0,0,1,1,2])
        for limits in [[1.],[1.,1.],[np.nan,3.]]:
            with self.assertRaises(ValueError):
                v.regimes(pd.Series([1.,5.]),limits)
        groups = np.arange(63)%3
        moved = v.placebo(groups,v.SEED)
        self.assertGreater((groups!=moved).mean(),.35)
        for j in range(0,len(groups),25):
            np.testing.assert_array_equal(np.sort(groups[j:j+25]),np.sort(moved[j:j+25]))
        np.testing.assert_array_equal(moved,v.placebo(groups,v.SEED))

    def test_prefix_only(self):
        frame = example()
        y = (frame.v_ret>0.).to_numpy(int)
        with self.assertRaises(ValueError):
            v.fit(frame.assign(label=y),y)
        with self.assertRaises(ValueError):
            v.fit(frame[frame.date_enc!=3],y[frame.date_enc!=3])
        with self.assertRaises(ValueError):
            v.fit(frame,y[1:])
        with self.assertRaises(ValueError):
            v.fit(frame,np.zeros_like(y))
        with patch("numpy.load",side_effect=AssertionError("unapproved file")):
            for key in ["offset_225","validation","early","unknown"]:
                with self.assertRaises(ValueError):
                    ev.read(key)
                with self.assertRaises(ValueError):
                    v.cache_period(key,None,None,None)
        self.assertEqual(len(v.WINDOWS),7)
        self.assertLessEqual(max(w[-1] for w in v.WINDOWS.values()),249)

    def test_shrinkage_and_high_only(self):
        ids = np.repeat([0,1,2],4)
        common = v.unit(np.tile([1.,2.,4.,6.],3),ids)
        local = v.unit(np.tile([4.,2.,1.,6.],3),ids)
        expert = {0:local,2:local}
        def scores(**options):
            return v.blend(common,expert,ids,ids,[20,40,60],**options)
        out = scores()
        expected = .75*common[:4]+.25*local[:4]
        np.testing.assert_allclose(out[:4],expected/expected.std())
        np.testing.assert_allclose(out[4:8],common[4:8])
        np.testing.assert_allclose(scores(hard=True)[ids!=1],local[ids!=1])
        np.testing.assert_allclose(scores(high_only=True)[ids!=2],common[ids!=2])
        np.testing.assert_allclose(scores(high_only=True)[ids==2],out[ids==2])

    def test_partial_correlation(self):
        rng = np.random.default_rng(199)
        q = rng.normal(size=(500,3))
        x,y,z = np.linalg.qr(q-q.mean(axis=0))[0].T
        row = ev.similarity(.5*x+y,x,{"scaled20":x-2*y,"other":x+2*z})
        self.assertAlmostEqual(row["corr_scaled20"],-1.)
        self.assertAlmostEqual(row["beyond_scaled_sd"],0.)
        self.assertLess(abs(row["corr_other"]),.025)

    def test_group_auc_matches_direct_filter(self):
        rng = np.random.default_rng(34)
        d = np.repeat(np.arange(20),50)
        y = np.tile([0,1],500)
        score = rng.integers(-3,5,size=len(d))
        _,w,den,_,_ = ev.check.ev.block_metrics(y,d,score)
        select = np.arange(20)%3==1
        actual = ev.conditional(w,den,select)
        mask = select[d]
        direct = ev.check.slice_auc(d[mask],y[mask],score[mask])
        for key,value in actual.items():
            self.assertAlmostEqual(value,direct[key])


class Historical(unittest.TestCase):
    def test_scored_masks_and_moments(self):
        for period in v.WINDOWS:
            dates,y,models,peers,_,bins = ev.read(period)
            ids = dates-dates.min()
            day,_,std = v.price.stock.center(models["V21"],ids)
            for name,x in models.items():
                center,_,sd = v.price.stock.center(x,ids)
                np.testing.assert_allclose(center,0. if name=="independent" else day,atol=1e-10,rtol=0.)
                np.testing.assert_allclose(sd,1. if name=="independent" else std,atol=1e-10,rtol=0.)
            compare = bins[ids]==v.MIDDLE
            np.testing.assert_allclose(models[v.MAIN][compare],models["scaled20"][compare],atol=1e-12)
            self.assertEqual(set(peers),set(ev.RIVAL))
            self.assertEqual(len(y),len(ids))

    def test_replay_no_controls_and_one_snapshot(self):
        history = v.price.nodes("Train")
        labels = v.truth(history)
        keep = history.date_enc<=98
        model = v.fit(history.loc[keep],labels[keep])
        self.assertIsNone(model.raw)
        self.assertEqual(len(model.controls),0)
        with self.assertRaises(ValueError):
            v.stock_scores(model,history.loc[history.date_enc==99])
        dates,_,scores,_,_,bins = ev.read("100")
        chosen = np.array([100+np.flatnonzero(bins==k)[0] for k in range(3)])
        mask = np.isin(dates,chosen)
        actual = v.apply(model,history.loc[history.date_enc.isin(chosen)],scores["V21"][mask])
        np.testing.assert_allclose(actual,scores[v.MAIN][mask],atol=1e-12,rtol=0.)
        for d in chosen:
            single = v.apply(model,history.loc[history.date_enc==d],scores["V21"][dates==d])
            np.testing.assert_allclose(single,scores[v.MAIN][dates==d],atol=1e-12,rtol=0.)

    def test_record_and_gates(self):
        info = json.loads(v.RECORD.read_text(encoding="utf-8"))
        self.assertFalse(info["test_used"] or info["validation_used"])
        for name,digest in info["sha256"].items():
            path = ev.Path(__file__).with_name(name) if name.endswith(".py") else v.OUT/name
            self.assertEqual(digest,hashlib.sha256(path.read_bytes()).hexdigest())
        res = pd.read_csv(v.OUT/"summary.csv")
        bands = pd.read_csv(v.OUT/"band_summary.csv")
        gates = ev.gate(res,bands)
        self.assertEqual(info["validation_eligible"],bool(gates.passed.all()))
        self.assertEqual(set(gates.loc[~gates.passed,"condition"]),
                         {"pooled_over_placebo_mean","high_daily_over_placebo_mean"})


if __name__=="__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        unittest.main(verbosity=2)
