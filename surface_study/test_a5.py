"""Regression and integrity checks for the A5 transfers and execution model."""
import json
import unittest
import numpy as np
import pandas as pd

from .a1.model import TARGETS,performance
from .a2.simulate import simulate
from .a3.rollout import closed
from .a5.calibrate import profile
from .a5.common import ROOT,DATA,policies,seeds,walk,sphere_field,select
from .a5.experiments import Meridian,design,suite
from .a5.motion import Move,Motion,separation,DX,GAP,RADIUS
from .a5.tracks import periodic_minimum
from .geometry import panel,surface
from .a1.model import reactive


class Transfer(unittest.TestCase):
    def test_partition_and_modulation(self):
        self.assertEqual([len(seeds(k)) for k in ('calibration','geometry','motion','planar')],[96,500,30,20])
        q = design('sphere')
        np.testing.assert_allclose(q.sum((1,2,3)),1)
        np.testing.assert_allclose(q.sum(2),np.repeat(q[:1].sum(2),3,axis=0))
        self.assertAlmostEqual(50*abs(q[1]-q[2]).sum(),10.)
        with self.assertRaises(ValueError):
            profile(np.full((3,2,4,4),1/32))

    def test_cylinder_point_agrees_with_a4(self):
        seed = seeds('geometry')[0]
        gain,models = policies()
        one,_ = simulate(seed)
        for platform in ('fixed','mobile'):
            two,_ = closed((seed,platform,gain,models,4))
            rows,mass,_ = suite(seed,'cylinder',platform)
            for c in 'ABCDEF':
                which = [i for i,t in enumerate(rows) if t['condition']==c]
                if c in 'AB':
                    ref = next(t for t in one if t['platform']==platform and t['mode']==
                        ('MaskOld' if c=='A' else 'M') and t['passes']==12 and t['rule']=='random')
                    metrics = performance([mass[which[0]]]*3)
                else:
                    ref = next(t for t in two if t['condition']==c)
                    metrics = performance(mass[which])
                for k in ('tv','swap',*TARGETS):
                    self.assertAlmostEqual(ref[k],metrics[k],places=9)

    def test_sphere_chart(self):
        u = np.arange(1,24)/24
        for p in range(4):
            np.testing.assert_allclose(surface('meridians',u,1,p),
                                       surface('meridians',u,0,(p+1)%4),atol=1e-12)
            for name in TARGETS:
                rule = reactive(name,.05)
                adapter = Meridian(rule,None)
                for x in range(1,24):
                    for s in [-1,1]:
                        self.assertEqual(adapter.views[p][((3*x//2)-(s<0))//9][0],
                                         rule.contrast[p][min(x,x+s)//6])
        h = walk(250000,'meridians','M',passes=12)
        q,extra = sphere_field(h,select(h,.3))
        self.assertAlmostEqual(q.sum(),1.)
        self.assertLessEqual(extra['core_pct'],q[0].sum()*100)
        self.assertTrue(all(panel(c.i,'meridians')==panel(c.j,'meridians') for c in h.contacts))
        with self.assertRaises(ValueError):
            suite(250000,'sphere','fixed')

    def test_periodic_separation_and_hold(self):
        left = Move(0,0,0,1,35,0,1,1,-1,35)
        right = Move(1,0,0,1,0,0,-1,1,-1,0)
        hold = Move(1,0,0,0,1,1,0,0,-1,1)
        self.assertAlmostEqual(separation(left,right),0)
        self.assertAlmostEqual(separation(left,hold),DX)
        a = (np.array([0,1]),np.array([35,36])*DX,np.array([0,.032]))
        b = (np.array([0,1]),np.array([0,-1])*DX,np.array([0,.032]))
        self.assertAlmostEqual(periodic_minimum(a,b),0)
        env = Motion('mobile',None)
        env.start([35,8,17,26])
        env.hold(1,0,0,1)
        self.assertIsNone(env.admit(0,0,35,0,1,1,1,(1,)))
        self.assertEqual(env.admit(0,.1,35,0,1,1,1,(-1,1))[0],-1)

    def test_recorded_pairing(self):
        audit = json.loads((DATA/'audit.json').read_text())
        self.assertGreaterEqual(audit['tracks']['min_mobile_center_m'],2*RADIUS+GAP)
        t = pd.read_csv(DATA/'completion.csv')
        self.assertEqual(t.attempts.sum(),480)
        self.assertTrue((t.complete+t.blocked+t.timeout==t.attempts).all())
        self.assertEqual(t.complete.sum(),audit['tracks']['verified_motion_paths'])
        for stage in ('geometry','motion'):
            d = pd.read_csv(DATA/(stage+'_effects.csv'))
            label = 'geometry' if stage=='geometry' else 'setting'
            a,b,c = (('cylinder','sphere','sphere_minus_cylinder') if stage=='geometry'
                     else ('paired_point','execution','execution_minus_point'))
            val = d.pivot(index=['platform','contrast','metric'],columns=label,values='mean')
            np.testing.assert_allclose(val[b]-val[a],val[c],atol=1e-8)
            self.assertTrue((d.groupby(['platform','contrast','metric']).n.nunique()==1).all())
