"""Exercise V128 on a regenerated historical V122 candidate."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import risk_v128 as risk
from market_v121 import history,signals
from conditions_v122 import proposals
from estimate_v127 import forecast_one
from threadpoolctl import threadpool_limits

class ReplayTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(risk.estimate(np.zeros(45))['damped'],0)
        np.testing.assert_allclose(forecast_one(np.ones((20,2))*.6,np.ones(20)*.6,np.ones(20)*.6,np.ones((3,2))*.52),0)
    def test_mirror(self):
        a=np.array([-.03,.004,.005,.009,.15])
        z=risk.estimate(a)
        r=risk.estimate(-a)
        self.assertLess(abs(z['damped']),abs(z['median']))
        self.assertAlmostEqual(z['left'],-r['right'])
        self.assertAlmostEqual(z['damped'],-r['damped'])
    def test_export(self):
        h=history(False)
        rows=[]
        for a in (100,150,200):
            x=h.loc[a:a+49]
            s=signals(h.loc[:a-2],x)
            u=pd.read_parquet(f'outputs/v10/baseline_{a}.parquet',columns=['date_enc','sample_id','label'],
                filters=[('date_enc','>=',a),('date_enc','<=',a+49)])
            with np.load(f'outputs/v19/{a}.npz') as ar:
                np.testing.assert_array_equal(ar['label'],u.label)
                np.testing.assert_array_equal(ar['dates'],u.date_enc)
                pred=proposals(ar['both'],ar['dates'],s,x)['only_tail']
            rows.append(u.drop(columns='label').assign(origin=a,score=pred))
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'replay.csv'
            df=pd.concat(rows,ignore_index=True)
            df.sample(frac=1,random_state=128).to_csv(p,index=False)
            tabs=risk.candidate_tables(p,'V73')
            for t in tabs:
                z=risk.table(str(t.days.min()))
                np.testing.assert_array_equal(t.wins,z.wins[[-3,-1]])
            f=risk.report(tabs,.64644)
            q=pd.read_csv(risk.OUT/'detail.csv').query("target=='public' and key=='V122'")
            np.testing.assert_allclose(f.shadow,q.damped+.64644,atol=1e-12,rtol=0)
            df.iloc[:10].to_csv(p,index=False)
            with self.assertRaises(AssertionError):risk.candidate_tables(p,'V73')
    def test_stored_counts(self):
        old=pd.read_csv('Results/V126/scores.csv',index_col='model')
        self.assertEqual(len(old),14)
        self.assertLess(old.loc['V122','validation'],old.loc['V121','validation'])
        self.assertGreater(old.loc['V122','sparse'],old.loc['V121','sparse'])
        self.assertAlmostEqual(old.loc['V122','public']-old.loc['V121','public'],.01196)

if __name__=='__main__':
    with threadpool_limits(1):unittest.main()

