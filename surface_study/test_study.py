import unittest
from pathlib import Path
import csv
import gzip
import numpy as np
from open_surface.model import build
from .geometry import (GEOM, family, walk, panel, on_mold, hybrid_ids, settle, thickness,
                       WIDTH, L, R, RS, K, segments, samples)
from .measure import Sensor
from .pilot import SCENES, TEST, TRAIN, features, error
from .check import HOLDOUT

class Study(unittest.TestCase):
    def test_path_controls(self):
        for s in (152000,153001):
            for g in GEOM+('meridians',):
                h=walk(s,family(g))
                m=on_mold(h,g)
                self.assertEqual(m.shape,(16,49,3))
                np.testing.assert_allclose(m[4:,0],m[:-4,-1],atol=1e-12)
                for c in h.contacts:
                    np.testing.assert_allclose(m[c.i,c.a],m[c.j,c.b],atol=1e-12)
                    self.assertEqual(panel(c.i,family(g)),panel(c.j,family(g)))
                if family(g)=='open':
                    orig=build(s)
                    np.testing.assert_array_equal(orig.uv,h.uv)
                    self.assertEqual(orig.contacts,h.contacts)
                if family(g) in ('closed','meridians'):
                    np.testing.assert_allclose(np.linalg.norm(m,axis=-1),RS,atol=1e-12)
                for ids in ([],hybrid_ids(h),list(range(len(h.contacts)))):
                    x=settle(m[:,[0,-1]],h.contacts,ids,True)
                    np.testing.assert_allclose(x[:,[0,-1]],m[:,[0,-1]],atol=1e-12)
                    for i in ids:
                        c=h.contacts[i]
                        np.testing.assert_allclose(x[c.i,c.a],x[c.j,c.b],atol=1e-12)
                    if g in ('flat','equator'):
                        self.assertLess(thickness(x),1.e-12)
                    if family(g)=='open':
                        y=settle(on_mold(h,g,1.18)[:,[0,-1]],h.contacts,ids)
                        np.testing.assert_array_equal(y,x)
                    if g=='sphere':
                        self.assertLessEqual(np.abs(x[...,2]).max(),.45*RS+1e-12)
    def test_no_lookahead(self):
        for g in SCENES:
            h=walk(152001,family(g))
            original=features(h,g)
            self.assertTrue(len(original))
            h.uv[:,1:]=0
            np.testing.assert_array_equal(original,features(h,g))
    def test_analytic_normal_hits(self):
        for g in ('flat','cylinder'):
            sensor=Sensor(g,128)
            p=samples(g,128)[0]
            if g=='cylinder':
                line=np.array([[[.75*R,0,-3*R],[.75*R,0,3*R]]])
                theta=np.arctan2(p[...,1],p[...,0])
                ref=np.abs(theta)<=np.arcsin(WIDTH/(1.5*R))
                axis=line.copy()
                axis[...,0]=0
                self.assertEqual(sensor.hits(axis).sum(),0)
            else:
                line=np.array([[[-.5,0,.02],[.5,0,.02]]])
                ref=np.abs(p[...,1])<=WIDTH/2
            np.testing.assert_array_equal(sensor.hits(line),ref.ravel())
            np.testing.assert_array_equal(sensor(line),sensor(np.concatenate([line,line])))
            np.testing.assert_array_equal(sensor(line),sensor(line[:,::-1]))
            self.assertAlmostEqual(sensor.areas.sum(),1.)
    def test_ray_against_independent_distance(self):
        # Minimize the distance from points of the fiber to each finite ray
        # by convex one-dimensional search; no compiled tree is used here.
        rng=np.random.default_rng(12)
        for g in SCENES:
            s=Sensor(g,24)
            a,b=s.rays.reshape(-1,2,3).transpose(1,0,2)
            d=b-a
            def norm(q):
                z=q-a
                t=np.clip((z*d).sum(1)/(d*d).sum(1),0,1)
                return np.linalg.norm(z-t[:,None]*d,axis=1)
            for _ in range(5):
                u,v=rng.uniform(-.4,.4,(2,3))
                lo=np.zeros(len(a));hi=np.ones(len(a))
                for k in range(52):
                    l=(lo*2+hi)/3
                    r=(hi*2+lo)/3
                    left=norm(u+l[:,None]*(v-u))<norm(u+r[:,None]*(v-u))
                    hi=np.where(left,r,hi)
                    lo=np.where(left,lo,l)
                expected=norm(u+lo[:,None]*(v-u))<.03
                np.testing.assert_array_equal(s.hits([[u,v]],width=.06),expected)
    def test_frozen_runs(self):
        self.assertEqual(len(set(TRAIN)|set(TEST)|set(HOLDOUT)),len(TRAIN)+len(TEST)+len(HOLDOUT))
        # Frozen regression columns from the pre-density screening runs.
        with gzip.open(Path(__file__).with_name('fixtures')/'geometry.csv.gz','rt') as f:
            records = list(csv.DictReader(f))
        for g in SCENES:
            rows={(int(r['seed']),r['route'],r['policy']):r for r in records if r['g']==g}
            self.assertEqual(len(rows),7*len(HOLDOUT))
            for seed in HOLDOUT:
                self.assertEqual(rows[seed,'M','pj']['clips'],rows[seed,'M','random']['clips'])
                self.assertEqual(len({rows[seed,'M',p]['length'] for p in ('hybrid','none','pj','random')}),1)
            seed=HOLDOUT.start
            h=walk(seed,family(g))
            m=on_mold(h,g)
            ids=hybrid_ids(h)
            x=settle(m[:,[0,-1]],h.contacts,ids)
            s=Sensor(g,192)
            diag=error(s(segments(h,x,ids)),s)[1]
            self.assertAlmostEqual(diag,float(rows[seed,'M','hybrid']['diagonal']))
if __name__=='__main__':
    unittest.main()
