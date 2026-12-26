from collections import Counter
from itertools import product
import unittest

from report import contrast, draws, qualifies, interim, decision, pp, paired_tables
from prepare import new_weights


class TestReport(unittest.TestCase):
    def test_draw_counts_and_percentiles(self):
        for n in (2,3,5):
            expected = Counter(tuple(sorted(x)) for x in product(range(n),repeat=n))
            self.assertEqual(dict(draws(n)),dict(expected))

    def test_reversal_under_exclusion(self):
        rows = [dict(characters=c,errors={'speed':a,'natural':b}) for c,a,b in
                [(1000,120,150),(100,5,4),(10,2,1)]]
        scores = {k:dict(age3_equal=sum(r['errors'][k]/r['characters'] for r in rows)/3,
                         ages={x:.02 for x in '456'}) for k in ('speed','natural')}
        d = contrast(dict(speakers=rows,scores=scores),'speed','natural')
        self.assertEqual(d['net'],-28)
        self.assertEqual(d['improved'],1)
        self.assertEqual(d['worse'],2)
        self.assertLess(d['pooled'],0)
        self.assertGreater(d['equal'],0)
        self.assertGreater(d['without_top'],0)
        self.assertAlmostEqual(d['interval'][0],-3.)
        self.assertAlmostEqual(d['interval'][1],10.)

    def test_guardrails(self):
        p = dict(min_pooled_gain_pp=.5,min_speakers_improved=4,max_regression_pp_each_older=.1)
        x = dict(pooled=-.55,equal=-.1,improved=4,without_top=-.2,older={'4':.05,'5':0,'6':.01})
        self.assertTrue(qualifies(x,p))
        for bad in [dict(pooled=-.4),dict(equal=.01),dict(improved=3),dict(without_top=.01),dict(older={'4':.11})]:
            self.assertFalse(qualifies({**x,**bad},p))
        diffs = [dict(arm=a,ref=b,**x) for a,b in [('speed','natural'),('speed10','age'),
                                                    ('speed10','natural'),('zero3','natural')]]
        self.assertIn('0.550',decision(diffs,p)[1])
        self.assertEqual(pp(-.211111),'-0.211%p')

    def test_no_unearned_score(self):
        self.assertEqual(interim({}),[])
        m = {'arm':'speed','step':1000,'score':{'age3':.40,'age3_equal':.50},'control':{'age3':.42}}
        lines = interim({'latest':{'speed-monitor':m}})
        self.assertIn('-2.000%p',lines[-1])

    def test_unverified_paired_counts(self):
        dev = dict(scores={'natural':{}},weights={'natural':'same-id'},speakers=[])
        extra = dict(shared=2,weights={'natural':'same-id'},
                     models=dict(natural=dict(better=0,worse=0,unchanged=2877,net=0)))
        with self.assertRaises(AssertionError):
            paired_tables(extra,dev)
        extra['models']['natural']['unchanged']=2878
        extra['weights']['natural']='wrong-id'
        with self.assertRaises(AssertionError):
            paired_tables(extra,dev)

    def test_zero_gradient_mass(self):
        natural = dict(age3={'A':1.,'B':1.},other=1.,share=.026)
        high = dict(age3={'A':3.8,'B':3.8},other=.92,share=.10)
        prepared = new_weights({'natural':natural,'age':high})
        self.assertEqual(prepared['speed'],natural)
        self.assertEqual(prepared['speed10'],high)
        self.assertAlmostEqual(prepared['zero3']['other']*(1-natural['share']),1.)
        self.assertEqual(sum(prepared['zero3']['age3'].values()),0.)


if __name__ == '__main__':
    unittest.main()
