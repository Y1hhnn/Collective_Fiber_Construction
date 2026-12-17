"""Locality, matched branches, seed isolation and reproducibility of the frozen study."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from .a1.model import TARGETS, RATE, simulate, reactive, clip_ids
from .joining_rate import coins
from .a1.validate import protocol
from .a3.fit import frozen, ridge
from .a3.local import Policy, steer
from .a3.sampling import seeds, FEATURES, config
from .a3.trials import alternate, batch, coupled_rj, event, labels, pj_features, run_path
from .a3.rollout import closed, reroute, rejoin, paired_random

SAVED = Path(__file__).parent/'data/a3'
CFG = config()
GAIN = CFG['gain']
SEED = CFG['validate'][0]


class Prediction(unittest.TestCase):
    def test_partitions(self):
        ranges = protocol()['seed_ranges_inclusive']
        train,select,check = [set(seeds(k)) for k in ('train','select','validate')]
        self.assertEqual((len(train),len(select),len(check)),(5000,250,250))
        self.assertFalse(train&select or train&check or select&check)
        a,b = ranges['a4_test']
        self.assertFalse((train|select|check)&set(range(a,b+1)))
        with self.assertRaises(ValueError):
            seeds('a4_test')

    def test_reactive_replay_and_forced_choice(self):
        for platform in ('fixed','mobile'):
            for target in TARGETS:
                h,ids,_ = simulate(SEED,platform,'C',target,gain=GAIN)
                rr = reactive(target,GAIN)
                choices = []
                def observe(i,p,r,x,band,anchor,home,pref,seen,default):
                    choices.append(((i,p,r),default))
                    return default
                captured = run_path(SEED,platform,rr,observe)
                np.testing.assert_array_equal(captured.uv,h.uv)
                self.assertEqual(captured.contacts,h.contacts)
                self.assertEqual(coupled_rj(h,h,rr.contrast),ids)
                address,s = choices[len(choices)//2]
                same = alternate(SEED,platform,rr,h,address,s)
                np.testing.assert_array_equal(same.uv,h.uv)
                self.assertEqual(same.contacts,h.contacts)
                other = alternate(SEED,platform,rr,h,address,-s)
                np.testing.assert_array_equal(h.times,other.times)
                self.assertFalse(np.array_equal(h.uv,other.uv))
                alt_ids = set(coupled_rj(h,other,rr.contrast))
                old = dict(zip(map(event,h.contacts),coins(h)))
                for n,c in enumerate(other.contacts):
                    if event(c) in old:
                        # Same draw, but the new sector may have a different RJ threshold.
                        rate = RATE*(1+rr.contrast[c.u//9][c.v//6])
                        self.assertEqual(n in alt_ids,old[event(c)]<rate)

    def test_local_features(self):
        rr = reactive('diagonal',GAIN)
        h = run_path(SEED,'mobile',rr)
        c = h.contacts[10]
        value = pj_features(h,c,rr.contrast)
        # Later on-mold positions can be discarded without changing the observation.
        h.uv[:,1:] = -999
        h.contacts = []
        self.assertEqual(pj_features(h,c,rr.contrast),value)
        left = steer(0,3,3,1,35,34,-1,[-.5,2.5],rr.contrast)
        wrapped = steer(0,3,3,1,-1,-2,-1,[-.5,2.5],rr.contrast)
        self.assertEqual(left,wrapped)
        self.assertEqual((len(value),len(left)),(len(FEATURES),len(FEATURES)))

    def test_labels_and_baseline_identity(self):
        rows = labels(SEED,'fixed','diagonal',GAIN)
        self.assertEqual(len(rows),5)
        self.assertEqual(len({r['address'] for r in rows[1:]}),4)
        for row in rows:
            self.assertAlmostEqual(row['delta'],(2*row['first']-1)*(row['baseline']-row['other']))
        stats,_ = closed((SEED,'fixed',GAIN,frozen(SAVED),4))
        self.assertAlmostEqual(rows[0]['baseline'],stats[0]['diagonal'])
        self.assertEqual(batch((SEED,GAIN))[:5],labels(SEED,'fixed',TARGETS[0],GAIN))

    def test_fallback_and_ties(self):
        baseline = Policy((0.,)*30,0.,0.)
        rr = reactive('checkerboard',GAIN)
        h = run_path(SEED,'mobile',rr)
        d,(n,changes) = reroute(SEED,'mobile',rr,baseline)
        self.assertGreater(n,0)
        self.assertEqual(changes,0)
        np.testing.assert_array_equal(d.uv,h.uv)
        ids = clip_ids(h,'RJ','checkerboard')
        self.assertEqual(ids,rejoin(h,rr.contrast,ids,baseline))
        self.assertEqual(Policy((1.,),0.,.5).act((.5,),-1,-1,1),-1)
        self.assertEqual(Policy((1.,),0.,.5).act((-.6,),False,True,False),True)

    def test_matched_counts(self):
        h = run_path(SEED,'fixed',reactive('diagonal',GAIN))
        for k in (0,24,len(h.contacts)):
            draws = paired_random(h,k,4)
            self.assertEqual(len(draws),4)
            self.assertTrue(all(len(set(x))==len(x)==k for x in draws))
        _,actions = closed((SEED,'fixed',GAIN,frozen(SAVED),4))
        for t in TARGETS:
            table = {a['condition']:a for a in actions if a['target']==t}
            self.assertEqual(table['E']['crossings'],table['C']['crossings'])
            self.assertEqual(table['D']['crossings'],table['F']['crossings'])
            for n in range(4):
                self.assertEqual(table['E']['clips'],table[f'RandomK{n}']['clips'])

    def test_ridge_agrees_with_augmented_least_squares(self):
        rng = np.random.default_rng(37)
        x = rng.normal(size=(160,9))
        y = x[:,1]-2*x[:,3]+.35
        model = ridge(x,y,.1)
        z = (x-x.mean(0))/x.std(0)
        slopes = np.linalg.lstsq(np.vstack([z,4*np.eye(9)]),
                                 np.r_[y-y.mean(),np.zeros(9)],rcond=None)[0]
        np.testing.assert_allclose(model.weights,slopes/x.std(0),atol=1e-10)

    def test_frozen_assets(self):
        report = json.loads((SAVED/'audit.json').read_text())
        self.assertEqual(report['model_sha256'],sha256((SAVED/'models.json').read_bytes()).hexdigest())
        self.assertEqual(report['validation_seeds'],250)
        self.assertTrue(report['svd_verified'])
        with TemporaryDirectory() as folder:
            cfg = json.loads((SAVED/'models.json').read_text())
            cfg['protocol']['gain'] += 1
            (Path(folder)/'models.json').write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                frozen(folder)

    def test_summary_consistency(self):
        means = pd.read_csv(SAVED/'means.csv').set_index(['platform','condition'])
        effects = pd.read_csv(SAVED/'contrasts.csv').set_index(['platform','metric','contrast'])
        for p in ('fixed','mobile'):
            for metric in ('tv','swap'):
                for policy in ('D','E','F'):
                    r = effects.loc[p,metric,policy+'-C']
                    self.assertEqual(r.n,250)
                    self.assertAlmostEqual(r['mean'],means.loc[(p,policy),metric]-means.loc[(p,'C'),metric])
