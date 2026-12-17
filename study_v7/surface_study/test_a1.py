import csv
from pathlib import Path
import unittest

import numpy as np

from .a1.check import no_join_cap
from .a1.model import (H,B,REACH,W,PASSES,PLATFORMS,TARGETS,check_path,clip_ids,
                       route,reactive,simulate,targets,performance,on_mold)
from .a1.validate import protocol
from .geometry import R,settle
from .density_screen import material_grid

GAIN = protocol()['rr_gain']


class CylinderBaseline(unittest.TestCase):
    def test_configuration_guards(self):
        for kwargs in [dict(passes=0),dict(passes=12.0),dict(passes=5),dict(gain=.1)]:
            with self.assertRaises(ValueError):
                route(201000,'fixed','M',**kwargs)
        with self.assertRaises(ValueError):
            route(201000,'mobile','MaskOld',target='diagonal',gain=GAIN)
        with self.assertRaises(ValueError):
            reactive('checkerboard',np.nan)
        with self.assertRaises(ValueError):
            route(201000,'limited','M')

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

    def test_mask_and_common_timing(self):
        for platform in PLATFORMS:
            a,b=[],[]
            ha=route(201010,platform,'MaskOld',audit=a)
            hb=route(201010,platform,'M',audit=b)
            self.assertEqual([v for v in a if v[1]==0],[v for v in b if v[1]==0])
            self.assertFalse(np.array_equal(ha.uv,hb.uv))
            np.testing.assert_array_equal(ha.times,hb.times)
            self.assertEqual(clip_ids(hb,'RJ','angle_uniform'),clip_ids(hb,'random'))

    def test_local_bonus_and_ties(self):
        rr=reactive('diagonal',GAIN)
        self.assertEqual(rr(0,1,0,1), GAIN)
        self.assertEqual(rr(0,1,0,-1),-GAIN)
        self.assertEqual(rr(0,0,0,-1),-GAIN)
        self.assertEqual(rr(0,35,0,1),GAIN)
        self.assertEqual(rr(0,1,6,1),-GAIN)
        for platform in PLATFORMS:
            plain=route(201014,platform,'M')
            neutral=route(201014,platform,'M',target=TARGETS[0],gain=GAIN)
            np.testing.assert_array_equal(plain.uv,neutral.uv)
            self.assertEqual(plain.contacts,neutral.contacts)
            self.assertFalse(np.array_equal(plain.uv,route(201014,platform,'M',target='diagonal',gain=GAIN).uv))

    def test_replay_and_rj_geometry(self):
        for platform in PLATFORMS:
            h,ids,m=simulate(201008,platform,'C','checkerboard',gain=GAIN)
            again,j,other=simulate(201008,platform,'C','checkerboard',gain=GAIN)
            np.testing.assert_array_equal(h.uv,again.uv)
            np.testing.assert_array_equal(m,other)
            self.assertEqual(ids,j)
            plain,n,_=simulate(201008,platform,'C_nojoin','checkerboard',gain=GAIN)
            self.assertEqual(n,[])
            np.testing.assert_array_equal(h.uv,plain.uv)
            self.assertEqual(h.contacts,plain.contacts)
            mold=on_mold(h,'cylinder')
            x=settle(mold[:,[0,-1]],h.contacts,ids,audit=True)
            for k,c in enumerate(h.contacts):
                self.assertNotEqual(c.i%B,c.j%B)
                np.testing.assert_allclose(mold[c.i,c.a],mold[c.j,c.b],atol=1e-10)
                if k in ids:
                    self.assertEqual((c.u//9+c.v//6)%2,0)
                    np.testing.assert_allclose(x[c.i,c.a],x[c.j,c.b],atol=1e-10)
            q=material_grid(mold,x,(2,4,4))
            np.testing.assert_allclose(m,q/q.sum(),atol=1e-11)

    def test_scoring(self):
        q=targets()
        self.assertAlmostEqual(performance(q)['tv'],0.)
        self.assertAlmostEqual(performance(q)['swap'],10.)
        self.assertAlmostEqual(performance(q[[0,2,1]])['swap'],-10.)
        self.assertAlmostEqual(performance(q[[0,0,0]])['swap'],0.)
        with self.assertRaises(ValueError):
            performance(q*2)

    def test_unclipped_upper_bound(self):
        # An extremal reachable first span travels 6 slots, the rest 12 each.
        h=route(201006,'fixed','M')
        for i in range(B):
            start=h.uv[i,0,0]
            x=start
            for p in range(12):
                span=p*B+i
                dest=start+(6 if p%2==0 else -6)
                for step in range(H+1):
                    h.uv[span,step,0]=x%W
                    if step<H:
                        x += (1 if dest>x else -1) if x!=dest else (-1 if dest>start else 1)
        check_path(h,'fixed',12)
        mold=on_mold(h,'cylinder')
        x=settle(mold[:,[0,-1]],[],[])
        mass=material_grid(mold,x,(2,4,4))
        np.testing.assert_allclose(4*mass[0].sum(axis=0)[[0,-1]]/mass.sum(),
                                   no_join_cap(12),rtol=0,atol=1e-10)

    def test_mobile_reproduces_pre_a1(self):
        file=Path(__file__).parent/'fixtures/mobile.csv'
        with file.open() as f:
            rows=[r for r in csv.DictReader(f) if r['seed']=='175000' and r['policy']=='Random30'
                  and int(r['passes']) in PASSES]
        self.assertEqual(len(rows),2*len(PASSES))
        for row in rows:
            cond='B' if row['mode']=='M' else 'A'
            h,ids,field=simulate(175000,'mobile',cond,TARGETS[0],gain=GAIN,passes=int(row['passes']))
            self.assertEqual(len(h.contacts),int(row['crossings']))
            self.assertEqual(len(ids),int(float(row['clips'])))
            self.assertAlmostEqual(performance([field]*3)['tv'],float(row['tv']),places=8)


if __name__=='__main__':
    unittest.main()
