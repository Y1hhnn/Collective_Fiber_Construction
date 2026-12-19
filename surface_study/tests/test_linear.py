"""Linear self-state and independent replay, without local prototype dependencies."""
import unittest
import numpy as np
from scipy.stats import beta
from ..policy import (LinearWeights, QUANTILE_OFFSET, fields, join, route, reference_slots)
from ..task import B,H,W,PASSES
from ..study import DESIGNS
from ..replay import expected_joints, linear_prefix
from ..density import release
from ..geometry import on_mold
from ..metrics import score

# Fixed regression example from the standalone linear control, not the selected policy.
W0 = LinearWeights(.75,.028,.105,-.035,.012,.016,.06,.22,.05,.075,1.)


class LinearReference(unittest.TestCase):
    def test_common_quantiles(self):
        seed = 300020000
        q = np.random.default_rng(seed+QUANTILE_OFFSET).random(B*PASSES)
        for k,spec in DESIGNS.items():
            slots = reference_slots(seed,k)
            for i,u,v in [(0,0,0),(6,35,18),(47,21,23)]:
                h = (v+.5)/H
                m = 1-(1-spec.mean_radius((u+.5)*2*np.pi/W,h))/(4*h*(1-h))
                c = m*(1-m)/spec.sigma**2-1
                self.assertAlmostEqual(np.cos(slots[i][u][v]*np.pi/W),beta.ppf(q[i],m*c,(1-m)*c),10)

    def test_replay(self):
        for arm in 'ABC':
            log,audit = [],[]
            h = route(300020000,'fixed','T1',arm,W0,audit=log)
            ids = join(h,'T1',arm,W0,audit=audit)
            d,g = [[x[c.u][c.v] for c in h.contacts] for x in fields('T1')]
            self.assertEqual(ids,expected_joints(h,d,arm,W0,g,target='T1'))
            checks = linear_prefix(h,'T1',arm,W0,log,audit)
            row = checks[0]
            self.assertEqual(row['free']+row['reach']+row['noise'],B*H*PASSES)
            if arm=='A':
                self.assertEqual(row['rr_memory']+row['rj_memory'],0)
            if arm=='C':
                out = release(h,on_mold(h,'cylinder'),ids)
                self.assertEqual((len(h.contacts),len(ids)),(152,78))
                self.assertAlmostEqual(score(out,{'T1':DESIGNS['T1']})['T1'],.09969928787933546,10)

    def test_prediction_abstention(self):
        h = route(300020001,'mobile','T3','C',W0)
        abstain = lambda i,features,default: default
        other = route(h.seed,'mobile','T3','C',W0,decide=abstain)
        np.testing.assert_array_equal(h.uv,other.uv)
        self.assertEqual(join(h,'T3','C',W0),join(other,'T3','C',W0,decide=abstain))
