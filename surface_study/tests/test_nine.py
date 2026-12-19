"""Regression checks for the paired 108-cell objective and independent data flow."""
import unittest
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from shutil import copyfile
import numpy as np
import pandas as pd

from .. import nine, nine_plan, nine_panel as panel, material, studies
from ..policy import route, join
from ..study import DESIGNS
from ..controls import coins
from ..metrics import score
from ..geometry import on_mold
from ..density import release


class NinePanel(unittest.TestCase):
    def test_all_108_cells(self):
        x = np.tile(np.array([[.15,.13,.08],[.10,.10,.09]])[:,None,None,None,:],(1,2,6,3,1))
        self.assertEqual(x[...,2].mean(axis=(1,2,3)).argmin(),0)
        self.assertEqual(panel.aggregate(x).argmin(),1)
        np.testing.assert_allclose(panel.aggregate(np.eye(108).reshape(108,2,6,3,3)),1/108)
        with self.assertRaises(ValueError):
            panel.aggregate(x[...,:1])

    def test_production_ranking(self):
        idx = pd.MultiIndex.from_product([[7],panel.PLATFORMS,panel.KEYS,panel.ARMS],
                                         names=panel.INDEX).to_frame(index=False)
        rows = []
        for r,costs in [('R00',[.15,.13,.08]),('R01',[.10,.10,.09])]:
            for j,v in zip(['-1','-2','J00'],costs):
                rows.append(idx.assign(code=r+j,sw=v,clip=.5))
        df = pd.concat(rows)
        t = panel.ranking(df,['R00J00','R01J00'],1,[.05,.95])
        self.assertEqual(t.code.iloc[0],'R01J00')
        self.assertEqual(t.loc[t.reactive.idxmin(),'code'],'R00J00')
        df.loc[df.code=='R01J00','clip']=1.
        self.assertFalse(panel.ranking(df,['R01J00'],1,[.05,.95]).eligible.item())

    def test_cached_choices(self):
        codes = ['R00J02','R00J06','R03J07']
        seed = 499980000
        df = panel.simulate((seed,codes,[]))
        panel.validate_panel(df,[seed],codes)
        self.assertEqual(len(df),36*7)
        for bad in [df.iloc[1:],pd.concat([df,df.head(1)])]:
            with self.assertRaises(ValueError):
                panel.validate_panel(bad,[seed],codes)
        z = df.set_index(panel.INDEX+['code'])
        for name in codes:
            w = panel.GRID[name]
            for p,a,k in [('mobile','A','T4'),('fixed','B','T6'),('mobile','C','T2')]:
                h = route(seed,p,k,a,w)
                mold = on_mold(h,'cylinder')
                ids = np.flatnonzero(coins(h)<.3).tolist()
                for code,picked in [(name[:3]+'-1',[]),(name[:3]+'-2',ids),(name,join(h,k,a,w))]:
                    sw = score(release(h,mold,picked),{k:DESIGNS[k]})[k]
                    self.assertAlmostEqual(z.loc[(seed,p,k,a,code),'sw'],sw,12)

    def test_wrong_freeze(self):
        with self.assertRaises(ValueError):
            material.one((100,dict(version='invalid')))

    def test_seed_isolation(self):
        cfg = nine_plan.metadata()
        self.assertEqual(len(cfg['grid']),240)
        self.assertEqual(cfg['task']['pair'],[.6,.75])
        self.assertTrue(all(v['error_r'] and v['error_j'] for v in cfg['grid'].values()))
        self.assertIn('quantile',cfg['streams'])

    @unittest.skipUnless(nine.PUBLISHED.exists(),'No published nine-condition bundle')
    def test_freeze_and_corruption(self):
        result = nine.check(require_dev=True)
        self.assertEqual(result['logical_scores'],240*48*108)
        self.assertEqual(result['core'],132*result['development'])
        with TemporaryDirectory() as temp:
            p = Path(temp)
            for name in (*nine.ZERO_PUBLIC,*nine.DEV_PUBLIC,'complete.json'):
                copyfile(nine.PUBLISHED/name,p/name)
            f = json.loads((p/'frozen.json').read_text())
            f['weights']['b_j'] += 1
            (p/'frozen.json').write_text(json.dumps(f))
            with self.assertRaises(ValueError):
                nine.frozen(p)


class StudySplit(unittest.TestCase):
    def test_formal_amendment(self):
        root = nine.PUBLISHED
        before = json.loads((root/'protocol.json').read_text())
        plan = studies.formal_plan(root)
        self.assertEqual(plan,json.loads((root/'formal_plan.json').read_text()))
        self.assertEqual(len(studies.DEVELOPMENT),4)
        self.assertEqual(len(plan['mechanisms']),7)
        self.assertEqual({x for k in plan['sections'].values() for x in k},
                         set(before['families']['history']))
        for name,old in before['blocks'].items():
            if name!='test':
                self.assertEqual(plan['blocks'][name],old)
        self.assertEqual(plan['blocks']['test'],[500060000,500061519])
        row = next(q for q in plan['power'] if q['family']=='complexity_proxy')
        self.assertEqual(row['comparisons'],21)
        self.assertGreaterEqual(row['power'],.8)
        self.assertLess(studies.power(row['required_n']-16,row['planning_sd'],row['effect'],
                                      .05,row['comparisons']),.8)

    def test_interaction_pairs(self):
        seeds = [1,2,3]
        df = pd.DataFrame([dict(seed=s,platform=b,target=t,arm=a,percent=p,
                                sw=s+p*.001*(s if a=='B' else 0),crossings=100,joints=p)
                           for s in seeds for b in panel.PLATFORMS for t in panel.KEYS
                           for a in 'ABC' for p in studies.PERCENT])
        paired,radial = studies.probability_tables(df,seeds)
        self.assertEqual(len(radial),2*3*2*11)
        self.assertEqual(len(paired),3*2*11)
        mid = paired.query("platform=='pooled' and contrast=='peer' and percent==50").iloc[0]
        self.assertAlmostEqual(mid.change,.1)
        self.assertAlmostEqual(mid.change_lo,studies.estimate([.05,.1,.15])['lo'])
        self.assertTrue((paired.query('percent==0').change==0).all())
        with self.assertRaises(ValueError):
            studies.probability_tables(df.iloc[1:],seeds)
        df.loc[df.percent==50,'joints'] = 0
        with self.assertRaises(ValueError):
            studies.probability_tables(df,seeds)

    def test_joining_reuses_core(self):
        root = nine.PUBLISHED
        paired = pd.read_csv(root/'history_probability.csv')
        auxiliary = pd.read_csv(root/'auxiliary.csv').query("metric=='sw'")
        for row in paired[paired.percent.isin([0,30])].itertuples():
            name = row.contrast+('_none' if row.percent==0 else '_random')
            x = auxiliary[(auxiliary.contrast==name)&(auxiliary.platform==row.platform)].iloc[0]
            for field in ['n','mean','lo','hi']:
                self.assertAlmostEqual(getattr(row,field),x[field],places=10)
