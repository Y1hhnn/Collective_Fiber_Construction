"""Continuous targets, length conservation, and independent Wasserstein checks."""
import unittest

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import wasserstein_distance

from ..density import Material, release
from ..geometry import on_mold, R, walk
from ..metrics import (Resolution, amplitude, diagnostics, distance, projected, reference,
                       score, swap_penalty, target_distance)
from ..targets import TargetDistribution, TAU, targets


class Targets(unittest.TestCase):
    def setUp(self):
        self.t = targets()

    def test_parameter_domain(self):
        for args in ((0, .1, 0, 'uniform'), (.5, .5, 0, 'uniform'),
                     (.7, .1, .3, 'single_helix'), (.5, 0, 0, 'uniform'),
                     (.4, np.nan, 0, 'uniform'), (.6, .1, 0, 'unknown')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TargetDistribution(*args)
        q = self.t['T1']
        with self.assertRaises(ValueError):
            q.mean_radius(1, -.01)
        with self.assertRaises(ValueError):
            q.quantile(1.2, 0, .5)
        with self.assertRaises(ValueError):
            q.volume_density(0, .5, .5)

    def test_ring_atoms_and_quantiles(self):
        for q in self.t.values():
            np.testing.assert_array_equal(q.mean_radius(0, [0, 1]), [1, 1])
            np.testing.assert_array_equal(q.radial_std(0, [0, 1]), [0, 0])
            u = q.quantile([0., .5, 1.], 0., [0., .5, 1.])
            self.assertEqual((u[0], u[2]), (1., 1.))
            self.assertTrue(0 < u[1] < 1)
            with self.assertRaises(ValueError):
                q.pdf(.8, 0, 1)

    def test_pdf_volume_and_moments(self):
        x, weights = roots_legendre(1024)
        # Cluster nodes near the endpoints for the slower outer tail at m=0.75.
        u = np.sin((x+1)*np.pi/4)**2
        jacobian = np.pi/4*np.sin((x+1)*np.pi/2)
        for q in self.t.values():
            for theta, h in ((1., .5), (5., .2), (0., .88)):
                mass = weights*jacobian*q.pdf(u, theta, h)
                density = q.volume_density(u, theta, h)
                np.testing.assert_allclose(mass, weights*jacobian*density*TAU*u, atol=1e-13)
                mu = q.mean_radius(theta, h)
                self.assertAlmostEqual(mass.sum(), 1., places=8)
                self.assertAlmostEqual(np.sum(mass*u), mu, places=8)
                self.assertAlmostEqual(np.sum(mass*(u-mu)**2), q.radial_std(theta,h)**2, places=8)

    def test_local_gradient_and_section_moments(self):
        theta = TAU*np.arange(96)/96
        for q in self.t.values():
            f = q.local_features(theta, .5)
            self.assertAlmostEqual(f['mean'].mean(), q.m)
            self.assertAlmostEqual(f['mean'].var() + np.mean(f['std']**2), q.pooled_std(.5)**2)
            delta = (q.mean_radius(theta+1e-6,.5)-q.mean_radius(theta-1e-6,.5))/2e-6
            np.testing.assert_allclose(delta, f['angular_gradient'], atol=2e-10)
            np.testing.assert_allclose(q.mean_radius(theta+TAU,.5), f['mean'])

    def test_sampling(self):
        q = self.t['T2']
        sample = q.sample(10000, seed=1)
        np.testing.assert_array_equal(sample, q.sample(len(sample), seed=1))
        u, theta, h = sample.T
        self.assertTrue(np.all((0 <= u) & (u <= 1)))
        self.assertAlmostEqual(np.mean(h), .5, delta=.01)
        self.assertAlmostEqual(np.mean(theta/TAU), .5, delta=.01)
        self.assertAlmostEqual(np.mean(u), 1-2*(1-q.m)/3, delta=.005)

    def test_harmonic_sign_and_phase(self):
        h = Resolution().h
        theta = TAU*np.arange(48)/48
        for n in (1, 2):
            for phase in (0., .71, np.pi):
                name = ('single_helix', 'two_turn_helix')[n-1]
                t = TargetDistribution(.65,.1,.07,name,phase)
                r = t.mean_radius(theta,h[:,None])
                xy = np.stack((r*np.cos(theta), r*np.sin(theta)), axis=2)
                self.assertAlmostEqual(amplitude(xy, h, n, phase), .07)
                self.assertAlmostEqual(amplitude(xy, h, n), .07*np.cos(phase))
        with self.assertRaises(ValueError):
            amplitude(np.ones((len(h), 4, 2)),h,1)


class MaterialScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = walk(520005,'periodic',platform='fixed')
        cls.mold = on_mold(run,'cylinder')
        cls.material = release(run,cls.mold,[])

    def test_sections_and_mass(self):
        material = self.material
        a,b,weights = material.segments()
        self.assertEqual(a.shape,b.shape)
        self.assertTrue(np.all(np.diff(material.xyz[:,:,2],axis=1)>0))
        self.assertAlmostEqual(weights.sum(),np.linalg.norm(np.diff(self.mold,axis=1),axis=2).sum())
        ends = material.sections([0,1])
        np.testing.assert_allclose(np.linalg.norm(ends,axis=2),1)
        np.testing.assert_allclose(ends[0,4],self.mold[4,-1,:2]/R,atol=1.e-12)
        np.testing.assert_allclose(material.sections(.325)[0],.675*ends[0]+.325*ends[1],atol=1.e-12)
        for levels in (7,24,48):
            xyz,w = material.quadrature(levels)
            self.assertEqual(xyz.shape,(48*levels,3))
            self.assertAlmostEqual(w.sum(),weights.sum())
        with self.assertRaises(ValueError):
            material.sections([.1,1.1])
        broken = self.mold.copy()
        broken[0,0,0] += .1
        with self.assertRaises(ValueError):
            Material.from_paths(self.mold,broken)

    def test_empirical_distance_against_scipy(self):
        rng = np.random.default_rng(19)
        grid = Resolution(4,3,12,2)
        for n,m in ((3,10),(7,3),(8,8),(8,24)):
            x,y = [projected(rng.normal(size=(4,k,2)),grid) for k in (n,m)]
            exact = np.mean([wasserstein_distance(a,b) for X,Y in zip(x,y) for a,b in zip(X,Y)])
            self.assertAlmostEqual(distance(x,y),exact)
            self.assertAlmostEqual(distance(y,x),exact)

    def test_angular_structure(self):
        t = targets()
        for q in t.values():
            self.assertEqual(target_distance(q,q),0.)
            self.assertFalse(reference(q).flags.writeable)
        flat = TargetDistribution(.6,t['T1'].sigma,0.,'single_helix')
        self.assertEqual(target_distance(flat,t['T1']),0.)
        # At a fixed height the phase shift permutes azimuths. The 2-D score retains it.
        theta = TAU*np.arange(48)/48
        r1,r2 = [np.sort(t[name].quantile(.3,theta,.25)) for name in ('T2','T3')]
        np.testing.assert_allclose(r1,r2,atol=1.e-13)
        self.assertGreater(target_distance(t['T2'],t['T3']),.01)
        self.assertGreater(target_distance(t['T1'],t['T4']),.04)
        self.assertAlmostEqual(swap_penalty(.1,.2,.2,.1),.1)
        self.assertAlmostEqual(swap_penalty(.1,.2,.1,.2),0.)

    def test_release_diagnostics(self):
        t = targets()
        self.assertTrue(all(x > 0 for x in score(self.material,t).values()))
        for key in ('T1','T2','T3'):
            self.assertTrue(all(np.isfinite(v) for v in diagnostics(self.material,t[key]).values()))
