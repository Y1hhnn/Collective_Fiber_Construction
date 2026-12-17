"""A2 regressions. Seed-level pairing, observation isolation and replay invariants."""
import unittest

import numpy as np
import pandas as pd

from .a1.model import B, H, PASSES, PLATFORMS, simulate as baseline
from .a2.analysis import paired, temporal, validate
from .a2.simulate import MODES, alternate, matched, path_id, plan, simulate
from .geometry import walk


class StudyI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = range(plan()['first'],plan()['first']+2)
        trials = [simulate(s) for s in cls.seeds]
        cls.s,cls.e = [pd.DataFrame(x for batch in trials for x in batch[i]) for i in (0,1)]

    def test_development_scope_and_grid(self):
        self.assertEqual((plan()['first'],plan()['last']),(210000,210499))
        validate(self.s,self.e,self.seeds)
        self.assertEqual(len(self.e),24)
        self.assertTrue((self.s.swap==0).all())
        self.assertEqual(set(self.s.passes),set(PASSES))
        self.assertEqual(set(self.s.platform),set(PLATFORMS))

    def test_baseline_agreement(self):
        for platform in PLATFORMS:
            for mode,cond in zip(MODES,('A','B')):
                for rule,suffix in [('random',''),('none','_nojoin')]:
                    h,ids,mass = baseline(self.seeds.start,platform,cond+suffix,'diagonal',gain=0)
                    row = self.s[(self.s.seed==self.seeds.start)&(self.s.platform==platform)
                                 &(self.s['mode']==mode)&(self.s.passes==12)&(self.s.rule==rule)].iloc[0]
                    self.assertEqual(row.path,path_id(h))
                    self.assertEqual(row.clips,len(ids))
                    from .joining_validation import targets
                    self.assertAlmostEqual(row.tv,50*np.abs(mass-targets()).sum(axis=(1,2,3)).mean())

    def test_replay_and_one_switch(self):
        for platform in PLATFORMS:
            for mode in MODES:
                log,trace = [],[]
                h = walk(210001,'periodic',mode,passes=12,platform=platform,observation_log=log,audit=trace)
                self.assertEqual(len(log),B*H*12)
                self.assertTrue(all(x[4]==0 and x[5]==x[6] for x in log if x[1]==0))
                same = walk(210001,'periodic',mode,passes=12,platform=platform,flip_at=(0,0,0))
                self.assertEqual(path_id(h),path_id(same))
                ix = next(i for i,x in enumerate(log) if x[1]>=8 and x[-1]!=x[-2])
                branch = alternate(h,platform,log,ix)
                branch_trace = []
                independent = walk(210001,'periodic',mode,passes=12,platform=platform,
                                   flip_at=log[ix][:3],audit=branch_trace)
                self.assertEqual(trace[:ix],branch_trace[:ix])
                self.assertEqual(trace[ix][:6],branch_trace[ix][:6])
                self.assertEqual(branch_trace[ix][-1],log[ix][-1])
                self.assertEqual(path_id(branch),path_id(independent))
                self.assertNotEqual(path_id(h),path_id(branch))
                np.testing.assert_array_equal(h.times,branch.times)

    def test_invalid_switches(self):
        for address in [(-1,0,0),(0,12,0),(1,2,H),(1,2)]:
            with self.assertRaises(ValueError):
                walk(210001,'periodic',passes=12,flip_at=address)
        with self.assertRaises(ValueError):
            walk(210001,'periodic','Base',observation_log=[])

    def test_matched_and_infeasible_pairs(self):
        h = walk(210000,'periodic',passes=12)
        draws = matched(h,108)
        self.assertEqual(draws,matched(h,108))
        self.assertEqual(len(draws),4)
        for ids in draws:
            self.assertEqual(len(set(ids)),108)
        self.assertEqual(matched(h,len(h.contacts)+1),[])
        s = self.s.copy()
        use = (s.seed==210000)&(s.platform=='mobile')&(s.passes==12)&(s['mode']=='M')
        s = s[~(use & (s.rule=='matched'))].copy()
        s.loc[use,'crossings'] = 107
        s.loc[use & (s.rule=='random'),'clips'] = 31
        validate(s,self.e,self.seeds)
        m,c = paired(s)
        self.assertTrue((m[(m.platform=='mobile')&(m.passes==12)&(m.rule=='matched')].n==1).all())
        self.assertEqual(c[(c.platform=='mobile_minus_fixed')&(c.contrast=='matched_12')].iloc[0].n,1)
        self.assertTrue((c.loc[c.contrast=='random_12','n']==2).all())

    def test_paired_interaction(self):
        means,contrasts = paired(self.s.sample(frac=1,random_state=1))
        w = means.set_index(['platform','passes','rule','mode']).tv
        effects = []
        for p in PLATFORMS:
            effects.append((w[p,12,'random','M']-w[p,12,'random','MaskOld'])
                           -(w[p,12,'none','M']-w[p,12,'none','MaskOld']))
        result = contrasts.set_index(['platform','contrast'])
        self.assertAlmostEqual(result.loc[('mobile_minus_fixed','observation_x_joining'),'mean'],
                               effects[1]-effects[0])

    def test_audit_detects_corruption(self):
        for field,value in [('path','a'*64),('swap',1.),('tv',100.)]:
            s = self.s.copy()
            s.loc[s[s.rule=='none'].index[0],field] = value
            with self.assertRaises(ValueError):
                validate(s,self.e,self.seeds)
        with self.assertRaises(ValueError):
            validate(self.s.iloc[:-1],self.e,self.seeds)
        with self.assertRaises(ValueError):
            validate(self.s,self.e.iloc[:-1],self.seeds)

    def test_temporal_orientation_and_zero_stratum(self):
        e = self.e.copy()
        e['disagree'] = np.where(e.seed==210000,5,0)
        e['eligible'] = 20
        e['switched'] = e.base+np.where(e['mode']=='M',-2.,2.)
        e.loc[e.seed==210001,'switched'] = e.base
        table = temporal(e)
        np.testing.assert_allclose(table.loc[table.metric=='per_free','mean'],.25)
        self.assertTrue((table.loc[table.metric=='at_changed','n']==1).all())
