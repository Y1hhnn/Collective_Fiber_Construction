"""A4 regression, rejection of broken pairs and independent checks of inference."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from .a3.analysis import METRICS
from .a4.analysis import collapse, verify_second, replay_check
from .a4.estimands import estimate, holm, contrasts
from .a4.simulate import inputs, block

SAVED = Path(__file__).parent/'data/a4'


class MainExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,seeds,cls.gain,cls.policies = inputs()
        cls.seeds = [seeds[0],seeds[-1]]
        rows = [block((s,cls.gain,cls.policies)) for s in cls.seeds]
        cls.frames = [pd.DataFrame(a+b) for a,b in zip(*[r[:-1] for r in rows])]
        cls.shares = np.concatenate([r[-1] for r in rows])

    def test_seeds_and_agreement_with_a3(self):
        self.assertEqual(self.seeds,[240000,240499])
        verify_second(*self.frames[2:],self.shares,self.seeds)
        replay_check(self.frames,self.shares,self.seeds[0],self.gain,self.policies)

    def test_reject_missing_or_mismatched_controls(self):
        scores,actions,d = self.frames[2:]
        for name in ['RandomK1','PR_RandomK3']:
            a = actions.copy()
            a.loc[a.condition==name,'clips'] += 1
            with self.assertRaises(ValueError):
                verify_second(scores,a,d,self.shares,self.seeds)
        for s in (scores.iloc[1:],scores.assign(swap=scores.swap+1)):
            with self.assertRaises(ValueError):
                verify_second(s,actions,d,self.shares,self.seeds)
        with self.assertRaises(ValueError):
            verify_second(scores,actions,d.iloc[1:],self.shares,self.seeds)
        with self.assertRaises(ValueError):
            verify_second(scores,actions,d,self.shares[:,[0,2,1]],self.seeds)

    def test_draws_and_primary_unit(self):
        one,_,two,_,_ = self.frames
        reduced = collapse(two,METRICS)
        self.assertEqual(len(reduced),len(self.seeds)*2*11)
        for k in ('RandomK','PR_RandomK'):
            raw = two[two.condition.str.startswith(k)].groupby(['seed','platform']).swap.mean()
            result = reduced[reduced.condition==k].set_index(['seed','platform']).swap
            np.testing.assert_allclose(result,raw)
        tests = contrasts(one,reduced)
        self.assertEqual(set(tests.n),{2})
        self.assertEqual(len(tests),40)
        primary = tests[tests.family=='primary_tv'].set_index('contrast')
        tv = reduced.pivot(index=['seed','platform'],columns='condition',values='tv')
        self.assertAlmostEqual(primary.loc['RQ2','mean'],(tv.D-tv.C).mean())
        with self.assertRaises(ValueError):
            contrasts(one,reduced.drop(reduced[reduced.condition=='C'].index[0]))

    def test_paired_statistics(self):
        np.testing.assert_allclose(holm([.03,.001,.1,.02,.02]),[.08,.005,.1,.08,.08])
        for v in ([],[np.nan],[1.1],[-.01]):
            with self.assertRaises(ValueError):
                holm(v)
        x = np.array([0.,1.,1.1,2.,-.1])
        self.assertAlmostEqual(estimate(x)['p'],ttest_1samp(x,0.).pvalue)
        self.assertEqual(estimate([0.,0.])['p'],1)
        self.assertEqual(estimate([1.,1.])['p'],0)
        with self.assertRaises(ValueError):
            estimate([1.,np.nan])

    def test_reported_families(self):
        t = pd.read_csv(SAVED/'tests.csv')
        self.assertEqual(t.groupby('family').size().to_dict(),
            dict(primary_tv=4,platform_tv=8,rq4=12,swap=8,controls_tv=8))
        self.assertTrue((t.n==500).all())
        for _,g in t.groupby('family'):
            np.testing.assert_allclose(holm(g.p),g.p_holm,rtol=1e-8,atol=0)
        p = t[t.family=='platform_tv'].pivot(index='contrast',columns='platform',values='mean')
        avg = t[t.family=='primary_tv'].set_index('contrast')['mean']
        diff = t[(t.family=='rq4') & t.contrast.isin(p.index)].set_index('contrast')['mean']
        np.testing.assert_allclose(avg.loc[p.index],p.mean(axis=1))
        np.testing.assert_allclose(diff.loc[p.index],p.mobile-p.fixed)
