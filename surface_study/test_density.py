import unittest
import numpy as np
from .density_screen import R,material_grid,density_error,walk,solution,on_mold,hybrid_ids
from .density_targets import make_targets

class MaterialGridTests(unittest.TestCase):
    def test_chord_through_axis(self):
        m=R*np.array([[[-1.,0,0],[1.,0,0]]])
        mass=material_grid(m,m,(4,4,1))/R
        radial=np.diff(np.sqrt(np.arange(5)/4))
        for k in (0,2):
            np.testing.assert_allclose(mass[:,k,0],radial,atol=1e-12)
        self.assertAlmostEqual(mass.sum(),2.)
    def test_axis_and_mass(self):
        h=walk(154003,'periodic','M')
        m=on_mold(h,'cylinder')
        for ids in ([],hybrid_ids(h)):
            x,_=solution(h,m,ids)
            a=material_grid(m,x,(2,4,4))
            np.testing.assert_allclose(a.sum(),np.linalg.norm(np.diff(m,axis=1),axis=-1).sum(),atol=1e-11)
            np.testing.assert_allclose(a.sum(axis=(0,1))/a.sum(),.25,atol=1e-11)
            b=material_grid(m,x,(4,8,8))
            np.testing.assert_allclose(a,b.reshape(2,2,4,2,4,2).sum(axis=(1,3,5)),atol=1e-11)
            self.assertAlmostEqual(density_error(a,a/a.sum()),0.)
    def test_same_density_different_shadows(self):
        def pair(theta):
            angle=np.deg2rad([10.,theta])
            x,y=np.array([.4,.8])*[np.cos(angle),np.sin(angle)]
            arr=np.stack([x,y,np.zeros_like(x)],axis=1)
            return R*np.stack([arr-[0,0,2.4],arr+[0,0,2.4]],axis=1)
        a,b=pair(10.),pair(30.)
        np.testing.assert_allclose(material_grid(a,a,(2,4,4)),material_grid(b,b,(2,4,4)))
        from .measure import Sensor
        sensor=Sensor('cylinder',256,R)
        self.assertGreater(sensor(b).mean()-sensor(a).mean(),.009)
    def test_profile_targets(self):
        p=np.array([.16,.57,.57,.16])
        t=make_targets(p)
        for q in t.values():
            self.assertTrue(q.min()>0)
            np.testing.assert_allclose(q.sum(axis=0),1/16)
            np.testing.assert_allclose(q[0].sum(axis=0)*4,p)
            self.assertAlmostEqual(q.sum(),1)
        self.assertAlmostEqual(density_error(t['diagonal'],t['angle_uniform']),10.)
        with self.assertRaises(ValueError): make_targets(p,.2)
