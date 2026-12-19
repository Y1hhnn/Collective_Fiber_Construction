"""Regression tests for the amended panel and the two deployment callbacks."""
from dataclasses import replace
import json
import unittest

import numpy as np
import pandas as pd

from .. import formal, inference, metrics, nine, phase_c, policy, prediction, quadrature, training
from ..analysis import holm
from ..density import release
from ..geometry import on_mold
from ..nine_panel import GRID
from ..study import DESIGNS, FINE, read
from ..task import W


class LinearPrediction(unittest.TestCase):
    def test_c3_and_observations(self):
        w = GRID['R17J06']
        for b,k in [('fixed','T3'),('mobile','T5')]:
            args = (500030001,b,k,'C',w)
            original = policy.route(*args)
            moves,clips = [],[]
            def log(rows):
                def choose(key,x,default):
                    rows.append((key,x,default))
                    return default
                return choose
            h = prediction.route(*args,decide=log(moves))
            np.testing.assert_array_equal(original.uv,h.uv)
            np.testing.assert_array_equal(original.times,h.times)
            self.assertEqual(original.contacts,h.contacts)
            ids = prediction.join(h,k,'C',w,decide=log(clips))
            self.assertEqual(ids,policy.join(original,k,'C',w))
            self.assertTrue(moves and clips)
            self.assertEqual(len(clips),len(h.contacts))
            for kind,rows in [('PR',moves),('PJ',clips)]:
                self.assertEqual({len(x) for _,x,_ in rows},{len(training.FEATURES[kind])})
                self.assertEqual(len({key for key,_,_ in rows}),len(rows))
            for _,x,default in clips:
                expected = w.joint_score(x[0],x[1],x[-1],x[-2])
                self.assertAlmostEqual(expected,x[2],places=13)
                self.assertEqual(expected>0,default)
            mat = release(h,on_mold(h,'cylinder'),ids)
            for grid in (metrics.DEFAULT,FINE):
                fast = quadrature.score(mat,DESIGNS,grid)
                direct = metrics.score(mat,DESIGNS,grid)
                np.testing.assert_allclose(list(fast.values()),list(direct.values()),atol=1e-12,rtol=0)

    def test_pr_reflection(self):
        rule = policy.reactive('T6',GRID['R17J06'],seed=500030000)
        reflected = replace(rule,contrast=rule.contrast[::-1],
                            gradient=(-np.array(rule.gradient)[::-1]).tolist(),
                            slots=[d[::-1] for d in rule.slots])
        for x in [0,1,18,35]:
            a = (x-3)%W
            seen = (x-2.5,x-.5,x+1.5)
            rev = tuple((-x)%W+x-q for q in seen)
            def features(slot,anchor,pref,obs,policy_rule):
                base = policy.routing_features(slot,11,12,1,anchor,0,pref,obs,policy_rule.contrast)
                return base+prediction.route_extra(slot,anchor,12,11,4,pref,obs,policy_rule)
            x1 = features(x,a,1,seen,rule)
            x2 = features((-x)%W,(-a)%W,-1,rev,reflected)
            np.testing.assert_allclose(x1,-np.array(x2),atol=1e-12,rtol=0)

    def test_design(self):
        cfg = training.plan()
        self.assertEqual(cfg['blocks']['test'],[500060000,500061519])
        self.assertEqual(cfg['mechanisms'],inference.SPATIAL)
        self.assertEqual(cfg['weights'],json.loads((nine.PUBLISHED/'frozen.json').read_text())['weights'])
        self.assertEqual([len(cfg['features'][k]) for k in ('PR','PJ')],[34,21])

    def test_zero_response(self):
        data = pd.DataFrame([dict(seed=s,platform=b,target=t,condition=c,sw=.1,fine=.1)
                             for s in range(3) for b,t in training.CELLS
                             for c in formal.PRED+formal.material.ALL])
        tables = inference.paired_estimates(data)
        for name in ['history','prediction','complexity','cross_study']:
            np.testing.assert_allclose(tables[name]['mean'],0,atol=1e-12)
        self.assertTrue(tables['cross_study'].query("role=='primary'").p_holm.eq(1).all())


class FormalResults(unittest.TestCase):
    def test_release(self):
        result = phase_c.check()
        self.assertEqual(result['test_seeds'],1520)
        self.assertEqual(result['seed_cell_scores'],1520*12*26)
        self.assertEqual(result['test_labels'],1520*12*5)
        self.assertEqual(result['primary_families'],[9,7,21])
        for f in ('history','prediction','complexity'):
            frame = read(phase_c.PUBLISHED,f)
            for metric in ('sw','fine'):
                x = frame[frame.metric.eq(metric)&frame.p_holm.notna()]
                np.testing.assert_allclose(holm(x.p),x.p_holm,atol=1e-11)
        x = read(phase_c.PUBLISHED,'cross_study')
        self.assertEqual(set(x.contrast),set(inference.SPATIAL))
        self.assertFalse(x.duplicated(['metric','section','contrast','platform','factor']).any())
        self.assertTrue(x.n.eq(1520).all())

    def test_paired_decomposition(self):
        root = phase_c.PUBLISHED
        scores = pd.read_csv(root/'scores.csv.gz').pivot(
            index=['seed','platform','target'],columns='condition',values='sw')
        self.assertTrue(np.isfinite(scores).all().all())
        # Independently rebuild the paired totals from each platform-target cell.
        gains = {'history':{'peer':scores.B3-scores.C3,'join_none':scores.C1-scores.C3},
                 'prediction':{'synergy':scores.PR+scores.PJ-scores.C3-scores['PR+PJ']},
                 'auxiliary':{'increment_PR':scores.PJ-scores['PR+PJ'],
                              'increment_PJ':scores.PR-scores['PR+PJ']}}
        for table,contrasts in gains.items():
            stats = read(root,table).query("metric=='sw' and platform=='pooled'").set_index('contrast')
            for name,values in contrasts.items():
                paired = values.groupby('seed').mean()
                row = stats.loc[name]
                self.assertEqual(len(paired),row.n)
                self.assertAlmostEqual(paired.mean(),row['mean'],places=11)
                self.assertAlmostEqual(paired.std(),row.sd,places=11)
            if table=='history':
                self.assertAlmostEqual(stats.loc['peer','mean'],
                    stats.loc['routing','mean']+stats.loc['joining','mean'],places=11)
        sweep = read(root,'history_probability')
        for percent,values in [(0,scores.B1-scores.C1),(30,scores.B2-scores.C2)]:
            ref = sweep.query("platform=='pooled' and contrast=='peer' and percent==@percent").iloc[0]
            self.assertAlmostEqual(values.mean(),ref['mean'],places=11)
