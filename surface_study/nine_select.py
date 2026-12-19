"""Selection sees calibration seeds only. Lock all deployments before running validation."""
from dataclasses import asdict
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from .study import batch, complete, KEYS, PLATFORMS
from .controls import PERCENT
from .target_design import digest, write
from .nine_panel import GRID, validate_panel, ranking, fixed_one, run_panel, audit_one
from .nine_plan import load, block, check_activity


def read_raw(root,name):
    return pd.read_csv(root/(name+'.csv.gz'),float_precision='round_trip')


def thresholds(cfg,n):
    sel = cfg['selection']
    return math.ceil(n*sel['min_support_fraction']),sel['clip_limits']


def choose(df,cfg):
    seeds = block(cfg,'calibration')
    validate_panel(df,seeds,GRID)
    tab = ranking(df,GRID,*thresholds(cfg,len(seeds)))
    pool = tab[tab.eligible]
    if pool.empty:
        raise ValueError('No feasible shared controller')
    def winner(metric):
        return pool.sort_values([metric,'code']).iloc[0].code
    shared = winner('loss')
    chosen = dict(shared=shared,weights=asdict(GRID[shared]),third_column=winner('reactive'),
                  platform={b:winner(b) for b in PLATFORMS},
                  near={str(e):pool.loc[pool.loss<=pool.loss.min()+e,'code'].tolist()
                        for e in cfg['selection']['epsilon']})
    return tab,chosen


def fixed_choice(data,cfg):
    complete(data,dict(seed=block(cfg,'calibration'),platform=PLATFORMS,target=KEYS,percent=PERCENT))
    means = data.groupby(['platform','percent'],as_index=False).sw.mean()
    best = means.sort_values(['sw','percent']).drop_duplicates('platform')
    return means,dict(zip(best.platform,best.percent.map(int)))


def select(root,workers):
    cfg = load(root)
    tab,sel = choose(read_raw(root,'calibration'),cfg)
    tab.to_csv(root/'grid.csv',index=False)
    print('Eligible',int(tab.eligible.sum()),'shared',sel['shared'],'third',sel['third_column'],
          'platform',sel['platform'],'near',{k:len(v) for k,v in sel['near'].items()},flush=True)
    jobs = [(seed,sel['shared']) for seed in block(cfg,'calibration')]
    fixed = pd.DataFrame([x for y in batch(fixed_one,jobs,workers) for x in y],
                         columns=['seed','platform','target','percent','sw'])
    means,sel['best_fixed'] = fixed_choice(fixed,cfg)
    means.to_csv(root/'fixed_grid.csv',index=False)
    fixed.to_csv(root/'fixed_runs.csv.gz',index=False)
    sel['files'] = {k:digest(root/k) for k in ('protocol.json','calibration.csv.gz','grid.csv',
                                              'fixed_grid.csv','fixed_runs.csv.gz')}
    sel['selector'] = digest(Path(__file__))
    write(root/'selected.json',sel)
    print('Locked',sel['best_fixed'],flush=True)


def verify_lock(root,full=False):
    cfg = load(root)
    sel = json.loads((root/'selected.json').read_text())
    if sel['selector']!=digest(Path(__file__)) or any(digest(root/k)!=v for k,v in sel['files'].items()):
        raise ValueError('Selection inputs changed')
    if full:
        tab,selection = choose(read_raw(root,'calibration'),cfg)
        pd.testing.assert_frame_equal(pd.read_csv(root/'grid.csv'),tab)
        means,selection['best_fixed'] = fixed_choice(read_raw(root,'fixed_runs'),cfg)
        pd.testing.assert_frame_equal(pd.read_csv(root/'fixed_grid.csv'),means)
        if any(sel[key]!=value for key,value in selection.items()):
            raise ValueError('Failed to reproduce selection')
    return cfg,sel


def panels(cfg,sel):
    val = block(cfg,'validation')
    core = sorted({sel['shared'],sel['third_column'],*sel['platform'].values()})
    near = sorted(set().union(*sel['near'].values())-set(core))
    n = cfg['selection']['sensitivity_seeds']
    return val,core,val[:n],near


def validate(root,workers):
    cfg,sel = verify_lock(root,full=True)
    val,core,subset,near = panels(cfg,sel)
    main = run_panel(root,'validation',val,core,workers,[sel['shared']])
    tab = ranking(main,core,*thresholds(cfg,len(val)))
    tab.to_csv(root/'validation_grid.csv',index=False)
    print(tab.to_string(index=False),flush=True)
    jobs = [(seed,sel['shared']) for seed in val[:8]]
    checks = pd.DataFrame([x for y in batch(audit_one,jobs,workers) for x in y])
    check_activity(checks)
    checks.to_csv(root/'validation_checks.csv',index=False)
    if not tab.loc[tab.code==sel['shared'],'eligible'].item():
        raise ValueError('Frozen primary failed independent saturation check. No reselection.')
    if near:
        run_panel(root,'sensitivity',subset,near,workers)
