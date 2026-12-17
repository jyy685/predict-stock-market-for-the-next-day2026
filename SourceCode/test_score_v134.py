from itertools import combinations
from math import comb
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from design_v129 import draw,partition
from geometry_v130 import value,context,SCENES,weight
from review_v131 import get
from score_v134 import known,score
from fast_v132 import subset_auc
from pathlib import Path

class TestDesign(unittest.TestCase):
    def test_count(self):
        for n,k,g in [(205,18,12),(225,18,12),(13,4,3)]:
            self.assertAlmostEqual(partition(np.ones(n),k,g)[0,k],comb(n-(g-1)*(k-1),k))
        with self.assertRaises(ValueError):draw(np.ones(204),18,20,4)
    def test_weighted(self):
        w=np.array([1,4,1,2,3,2,2,1,2])
        a=[np.array(c) for c in combinations(range(len(w)),3) if min(np.diff(c))>=3]
        ps=np.array([w[s].prod() for s in a])
        self.assertEqual(ps.sum(),partition(w,3,3)[0,3])
        groups=draw(w,3,50000,134,3)
        for s,p in zip(a,ps):
            self.assertLess(abs((groups==s).all(1).mean()-p/ps.sum()),.01)
    def test_nolabel(self):
        x=context().iloc[:50]
        for s in SCENES:np.testing.assert_array_equal(weight(x,s),weight(x.drop(columns='y'),s))
    def test_pairs(self):
        t=known('V122','V73')[0]
        ix=draw(np.ones(50),4,80,6)
        np.testing.assert_allclose(value(t,ix,4),subset_auc(t,ix),rtol=0,atol=1e-12)
        np.testing.assert_allclose(value(t,ix,4),t.samples(ix),rtol=0,atol=1e-12)
    def test_identical(self):
        a=score(known('V122','V122'),'V122')
        np.testing.assert_array_equal(a.delta,0.)
    def test_control(self):
        t,n=get('long_validation')
        np.testing.assert_allclose(t.complete()[n.index('V122')],.7567106291680943,atol=1e-10)
        r=pd.read_csv('Results/V133/parts.csv')
        np.testing.assert_allclose(r.prior+r.between+r.late,r.d225_18,atol=1.e-12)
        for p in Path('Results/V132').glob('*.csv'):
            other=Path('outputs/v130/recheck')/p.name
            if other.exists():self.assertEqual(p.read_bytes(),other.read_bytes())
if __name__=='__main__':
    with threadpool_limits(1):unittest.main()

