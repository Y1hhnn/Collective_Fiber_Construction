import unittest
import numpy as np
from .joining_validation import (walk, on_mold, settle, hybrid_ids, PASSES, targets,
    gate, fixed_rules, evaluate, discrimination, density_error)
from .joining_rate import candidates, select

class JoiningValidation(unittest.TestCase):
    def test_legacy_release_preserved(self):
        h=walk(156000,'periodic','M')
        self.assertEqual(len(h.contacts),20)
        np.testing.assert_array_equal(h.uv,walk(156000,'periodic','M',passes=4).uv)
        val,_=evaluate(h,on_mold(h,'cylinder'),hybrid_ids(h))
        np.testing.assert_allclose(val[-3:],[26.570,27.545,26.789],atol=.00051)
        with self.assertRaises(ValueError):
            walk(157000,'periodic','M',passes=0)

    def test_passes_and_clips(self):
        for p in PASSES:
            h=walk(159000,'periodic','M',passes=p)
            m=on_mold(h,'cylinder')
            self.assertEqual(m.shape,(4*p,49,3))
            np.testing.assert_allclose(m[4:,0],m[:-4,-1],atol=1.e-11)
            choices=fixed_rules(h)
            self.assertListEqual(choices['Hybrid'],hybrid_ids(h))
            self.assertListEqual(select(h,.1),choices['Random10'])
            self.assertListEqual(select(h,.5),choices['Random50'])
            self.assertListEqual(select(h,0),[])
            self.assertListEqual(select(h,1),choices['All'])
            for ids in [choices['Spacing'],choices['All'],choices['NoJoin']]:
                x=settle(m[:,[0,-1]],h.contacts,ids,audit=True)
                np.testing.assert_allclose(x[...,2],m[...,2],atol=1.e-10)
                np.testing.assert_allclose(x[:,[0,-1]],m[:,[0,-1]],atol=1.e-11)
                for i in ids:
                    c=h.contacts[i]
                    np.testing.assert_allclose(x[c.i,c.a],x[c.j,c.b],atol=1.e-11)
                vals,mass=evaluate(h,m,ids)
                np.testing.assert_allclose(vals[-3:],[density_error(mass,q) for q in targets()])
                np.testing.assert_allclose(mass.sum(axis=(0,1)),.25)

    def test_local_target_and_controls(self):
        h=walk(159000,'periodic','M',passes=8)
        opts=candidates(h,.3)
        self.assertEqual(opts['Random'][0],opts['Target'][0])
        for j in (1,2):
            self.assertEqual(set(opts['Target'][j]),set(select(h,.6))&set(gate(h,j,1)))
        for key in ('NoJoin','Random','Spacing','Hybrid'):
            self.assertEqual(opts[key][0],opts[key][1])
            self.assertEqual(opts[key][1],opts[key][2])

    def test_swapped_labels(self):
        q=targets()
        err=np.array([[density_error(a,b) for b in q] for a in q])
        correct=discrimination(q,err)
        wrong=discrimination(q[[0,2,1]],err[[0,2,1]])
        self.assertAlmostEqual(correct[2],10.)
        self.assertAlmostEqual(wrong[2],-10.)
        self.assertAlmostEqual(correct[3],100.)
        tied=discrimination(q[[0,0,0]],err[[0,0,0]])
        self.assertAlmostEqual(tied[2],0.)
        self.assertAlmostEqual(tied[3],100./3)

if __name__=='__main__':
    unittest.main()
