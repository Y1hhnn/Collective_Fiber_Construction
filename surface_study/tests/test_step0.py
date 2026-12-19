"""End-to-end checks of the task lock, paired streams and policy interfaces."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

from ..controls import coins
from ..policy import Weights, route, join, demand_map
from ..prediction import labels, score
from ..replay import verify_history, expected_joints
from ..target_design import (BASE, CHECK, SURVEY, TOL, audit_seeds, check_one,
                             load_lock, summarize, survey)
from ..targets import targets
from ..validation import DATA, check


class StepZero(TestCase):
    def test_publication(self):
        record = check()
        self.assertEqual(record['targets'], 6)
        self.assertEqual(record['survey_builds'], 125952)
        self.assertEqual(record['check_builds'], 11136)
        tasks = targets()
        self.assertEqual([q.m for q in tasks.values()],[.60]*3+[.75]*3)
        self.assertTrue(all(q.sigma==.16 for q in tasks.values()))
        self.assertEqual([q.amplitude for q in tasks.values()],[0.,.04,.04]*2)
        exception = set()
        for v in pd.read_csv(DATA/'verification.csv').itertuples():
            q = tasks[v.target]
            if abs(v.m-q.m)>TOL[0] or abs(v.spread-q.pooled_std(.5))>TOL[1]:
                exception.add((v.platform,v.target))
        self.assertEqual(exception,set())

    def test_paired_random_streams(self):
        offsets = audit_seeds()
        first = {seed+d for seed in SURVEY for d in offsets}
        second = {seed+d for seed in CHECK for d in offsets}
        self.assertFalse(first & second)
        run = SimpleNamespace(seed=540000,contacts=range(3))
        np.testing.assert_array_equal(coins(run),[.28674186687085157,.7595613992204816,.6066185842190592])
        self.assertEqual(len(BASE),656)
        for i in range(96,len(BASE),2):
            self.assertEqual(BASE[i].reverse(),BASE[i+1])

    def test_one_seed(self):
        picks = json.loads((DATA/'selection.json').read_text())['probes']['fixed']
        rows,sweep,profiles,swaps = check_one((540000,'fixed',picks,targets()))
        self.assertEqual(list(map(len,(rows,sweep,profiles,swaps))),[6,28,144,9])
        self.assertEqual((rows[0]['crossings'],rows[0]['joints']),(278,90))
        self.assertAlmostEqual(rows[0]['sw'],.07956629266,places=9)
        for r in sweep:
            if r['amplitude']==0:
                self.assertEqual(r['response'],0.)
                self.assertAlmostEqual(r['reversal'],0.)

    def test_incomplete_pairs_and_overwrite(self):
        df = pd.DataFrame(dict(platform='fixed',seed=list(CHECK),x=1.))
        for invalid in (df.iloc[1:],pd.concat([df,df.iloc[:1]])):
            with self.assertRaises(ValueError):
                summarize(invalid,['platform'],['x'])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileExistsError):
                survey(root,1)
            (root/'selection.json').write_bytes((DATA/'selection.json').read_bytes())
            (root/'survey.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed'):
                load_lock(root)


class LocalPolicy(TestCase):
    def test_visibility_and_clip_replay(self):
        w = Weights()
        for arm in 'ABC':
            log = []
            h = route(260101,'mobile','T2',arm,w,audit=log)
            verify_history(h, arm, log)
            field = demand_map('T2')
            demand = [field[c.u][c.v] for c in h.contacts]
            self.assertEqual(join(h,'T2',arm,w),expected_joints(h,demand,arm,w))
        np.testing.assert_allclose(demand_map('T2'),demand_map(targets()['T2']))
        self.assertFalse(np.allclose(demand_map('T2'),demand_map('T3')))

    def test_counterfactual_interface(self):
        seed, platform, task, w = 260102,'fixed','T3',Weights()
        h = route(seed,platform,task,'C',w)
        ids = join(h,task,'C',w)
        base = score(h,task,ids)
        keep = lambda key, obs, default: default
        replay = route(seed,platform,task,'C',w,decide=keep)
        np.testing.assert_array_equal(h.uv,replay.uv)
        self.assertEqual(ids,join(replay,task,'C',w,decide=keep))
        rows = labels(seed,platform,task,w)
        self.assertEqual([r['kind'] for r in rows],['PR']+['PJ']*4)
        for r in rows:
            self.assertAlmostEqual(r['baseline'],base)
            sign = 1 if r['first'] else -1
            self.assertAlmostEqual(r['delta'],sign*(base-r['alternative']))
        with self.assertRaises(ValueError):
            route(seed,platform,task,'B',w,decide=keep)
        with self.assertRaises(ValueError):
            join(h,task,'A',w,decide=keep)
