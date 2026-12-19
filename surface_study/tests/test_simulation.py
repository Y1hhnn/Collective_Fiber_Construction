from collections import defaultdict
import unittest
import numpy as np
from ..task import B,H,W,PLATFORMS,REACH,SENSE,INERTIA
from ..geometry import material_pressure, walk, on_mold, check_path, R
from ..release import settle
from ..policy import Weights, join, route as build

PASSES = (4, 8, 12, 16, 20)


def route(seed, platform, mode, passes=12, audit=None):
    return walk(seed, 'periodic', mode, passes=passes, platform=platform, audit=audit)


class CylinderBaseline(unittest.TestCase):
    def test_configuration_guards(self):
        for passes in (0, 12.0):
            with self.assertRaises(ValueError):
                route(201000, 'fixed', 'M', passes)
        with self.assertRaises(ValueError):
            route(201000, 'limited', 'M')

    def test_platforms_and_passes(self):
        for p in PASSES:
            for platform in PLATFORMS:
                h = route(201003,platform,'M',passes=p)
                info = check_path(h,platform,p)
                self.assertEqual(h.uv.shape,(4*p,25,2))
                if platform=='fixed':
                    self.assertLessEqual(info['max_reach'],6)
                else:
                    self.assertGreater(info['max_reach'],6)
                self.assertGreater(info['seams'],0)
                mold=on_mold(h,'cylinder')
                steps=np.linalg.norm(np.diff(mold,axis=1),axis=2)
                np.testing.assert_allclose(steps,steps[0,0],rtol=0,atol=1e-12)
                self.assertAlmostEqual(steps.sum(),p*4*48*R*np.hypot(.1,2*np.sin(np.pi/72)))

    def test_observation_audit(self):
        # Reconstruct observations directly from completion times, including seam crossing.
        for mode in ('Base','M','MaskOld'):
            log=[]
            h=route(201005,'fixed',mode,audit=log)
            self.assertEqual(len(log),B*12*H)
            traces=[[] for _ in range(H)]
            for span,path in enumerate(h.uv):
                p,i=divmod(span,B)
                for r,(a,b) in enumerate(zip(path[:-1],path[1:])):
                    mid=(a[0]+.5*((b[0]-a[0]+W//2)%W-W//2))%W
                    traces[min(a[1],b[1])].append((h.times[i,p*H+r+1],p,i,mid))
            for i,p,r,t,x,band,seen,opts,_,_,ranks,s in log:
                expected=[]
                for end,other_pass,j,q in traces[band]:
                    if mode=='Base' or end>t or (mode=='MaskOld' and i!=j and other_pass<p):
                        continue
                    dx=(q-x+W//2)%W-W//2
                    if abs(dx)<=4:
                        expected.append(x+dx)
                self.assertEqual(tuple(sorted(expected)),seen)
                home=h.uv[i,0,0]
                feasible=tuple(d for d in (-1,1) if abs((x+d-home+18)%36-18)<=REACH)
                self.assertEqual(opts,feasible)
                self.assertEqual(ranks[opts.index(s)],max(ranks))

    def test_local_material_and_no_reservations(self):
        # Reconstruct every observation from the final paths and arrival clocks.
        for platform in PLATFORMS:
            for mode in ('M','Base','SelfHistory'):
                log = []
                path = route(260000, platform, mode, passes=4, audit=log)
                bands = defaultdict(list)
                for span, points in enumerate(path.uv):
                    p, owner = divmod(span, B)
                    for r, ((a,u), (b,v)) in enumerate(zip(points, points[1:])):
                        step = (b-a+W//2)%W-W//2
                        arrival = path.times[owner,p*H+r+1]
                        bands[min(u,v)].append((arrival,owner,p,a+step/2))

                total = 0
                for i,p,r,t,x,band,seen,options,forced,pref,ranks,action in log:
                    expected = []
                    for arrival,owner,prior,mid in bands[band]:
                        dx = (mid-x+W/2)%W-W/2
                        if arrival > t or abs(dx) > SENSE or mode == 'Base':
                            continue
                        if owner != i and (mode == 'SelfHistory' or
                                           (mode == 'MaskOld' and prior < p)):
                            continue
                        expected.append(x+dx)
                    self.assertEqual(tuple(sorted(expected)), seen)
                    total += len(seen)
                    if mode == 'SelfHistory' and p == 0:
                        self.assertFalse(seen)
                    for d,rank in zip(options,ranks):
                        pressure = sum((1-abs(x+d/2-q)/(SENSE+1))**2 for q in expected)
                        score = 0 if forced else round(-pressure+INERTIA*(d==pref),9)
                        self.assertEqual(rank,(score,d==pref))
                    self.assertEqual(ranks[options.index(action)],max(ranks))
                self.assertEqual(len(log), B*4*H)
                self.assertEqual(total == 0, mode == 'Base')

    def test_quadratic_pressure(self):
        self.assertAlmostEqual(material_pressure(.5,[.5,1.5,2.5,3.5,4.5]),2.2)
        for distance,delta in enumerate((.36,.28,.20,.12)):
            self.assertAlmostEqual(material_pressure(.5,[distance+.5])-
                                   material_pressure(-.5,[distance+.5]),delta)

    def test_joint_geometry(self):
        for platform in PLATFORMS:
            h = build(201008, platform, 'T3', 'C', Weights())
            ids = join(h, 'T3', 'C', Weights())
            mold = on_mold(h, 'cylinder')
            x = settle(mold[:,[0,-1]],h.contacts,ids,audit=True)
            for k,c in enumerate(h.contacts):
                self.assertNotEqual(c.i%B,c.j%B)
                np.testing.assert_allclose(mold[c.i,c.a],mold[c.j,c.b],atol=1e-10)
                if k in ids:
                    np.testing.assert_allclose(x[c.i,c.a],x[c.j,c.b],atol=1e-10)
