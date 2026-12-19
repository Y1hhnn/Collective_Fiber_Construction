"""Run, freeze and audit the nine-condition linear policy without touching Phase C."""
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

from . import nine_plan, nine_select, nine_analysis, material, phase_b, studies
from .nine_plan import VERSION, block, check_activity
from .nine_panel import GRID, validate_panel
from .study import read, PLATFORMS
from .target_design import digest, write
from .validation import check as check_targets

PUBLISHED = Path(__file__).parent/'data'/'nine'
ZERO_PUBLIC = ('design.json','pilot.csv.gz','pilot_checks.csv','protocol.json','selected.json',
               'frozen.json',*(k+'.csv' for k in ('grid','fixed_grid','validation_grid',
               'validation_checks','validation_cells','validation_effects','validation_swaps','validation_radial',
               'validation_spacing','deployments','near_effects','robustness')))
DEV_PUBLIC = ('formal_plan.json','history_probability.csv','probability_radius.csv') + tuple(
    k+'.csv' for k in ('cells','performance','stability','effects','auxiliary',
                   'complexity','probability','radial','development_radial','development_spacing',
                   'development_swaps','activity','history_sensitivity','joining','patterns'))
ZERO_RAW = ('calibration.csv.gz','fixed_runs.csv.gz','validation.csv.gz')
DEV_RAW = tuple(k+'.csv' for k in material.FILES)


def sha(root,files):
    return {f:digest(root/f) for f in files}


def expect(root,checks):
    if any(digest(root/f)!=v for f,v in checks.items()):
        raise ValueError('Changed locked file')


def freeze(root):
    if (root/'frozen.json').exists():
        raise ValueError('Already frozen')
    cfg,sel = nine_select.verify_lock(root,full=True)
    check_activity(read(root,'validation_checks'))
    nine_analysis.validation(root,cfg,sel)
    files = sha(root,('protocol.json','selected.json','validation_grid.csv','validation_checks.csv'))
    frozen_spec = dict(version=VERSION,name='C3',policy=sel['shared'],weights=sel['weights'],
                       best_fixed=sel['best_fixed'],targets=cfg['task']['targets'],
                       objective='nine',validated={b:True for b in PLATFORMS},files=files)
    write(root/'frozen.json',frozen_spec)
    return finish(root,False)


def frozen(root):
    cfg = nine_plan.load(root)
    sel = json.loads((root/'selected.json').read_text())
    f = json.loads((root/'frozen.json').read_text())
    expect(root,f['files'])
    if (f['version']!=VERSION or f['objective']!='nine' or f['name']!='C3'
        or f['policy']!=sel['shared'] or f['weights']!=asdict(GRID[f['policy']])
        or f['weights']!=sel['weights'] or f['best_fixed']!=sel['best_fixed']
        or f['targets']!=cfg['task']['targets'] or not all(f['validated'][b] for b in PLATFORMS)):
        raise ValueError('Wrong controller, target or task version')
    return cfg,f


def inventory(root,dev):
    cfg,f = frozen(root)
    sel = json.loads((root/'selected.json').read_text())
    val,core,subset,extra = nine_select.panels(cfg,sel)
    grid = read(root,'grid')
    ncal = len(block(cfg,'calibration'))
    nd = len(block(cfg,'development')) if dev else 0
    count = len({k[:3] for k in GRID})
    summary = dict(version=VERSION,policy=f['policy'],best_fixed=f['best_fixed'],
                   candidates=len(GRID),eligible=int(grid.eligible.sum()),calibration=ncal,
                   logical_scores=108*ncal*len(GRID),paths=36*ncal*count,
                   releases=36*ncal*(len(GRID)+2*count),validation=len(val),
                   near={k:len(v) for k,v in sel['near'].items()},sensitivity_seeds=len(subset),
                   development=nd,core=nd*132,development_paths=nd*36,test_run=False)
    if dev:
        plan = json.loads((root/'formal_plan.json').read_text())
        summary.update(studies=['I','II'],sweep_rows=nd*36*len(plan['probabilities']),
                       formal_seeds=len(block(plan,'test')),
                       cross_study_tests=len(plan['mechanisms'])*len(plan['families']['moderators']))
    public = ZERO_PUBLIC+(DEV_PUBLIC if dev else ())
    raw = ZERO_RAW+(('sensitivity.csv.gz',) if extra else ())+(DEV_RAW if dev else ())
    return summary,public,raw


def finish(root,dev):
    summary,public,raw = inventory(root,dev)
    write(root/'complete.json',dict(summary=summary,published=sha(root,public),raw=sha(root,raw)))
    return summary


def check(root=None,require_dev=False):
    full = root is not None
    root = Path(root) if full else PUBLISHED
    check_targets()
    meta = json.loads((root/'complete.json').read_text())
    dev = bool(meta['summary']['development'])
    if require_dev and not dev:
        raise ValueError('Missing Study I and II development batch')
    summary,public,raw = inventory(root,dev)
    if (summary!=meta['summary'] or meta['published']!=sha(root,public)
            or set(meta['raw'])!=set(raw)):
        raise ValueError('Incomplete or changed run manifest')
    cfg,f = frozen(root)
    sel = json.loads((root/'selected.json').read_text())
    expect(root,{k:v for k,v in sel['files'].items() if k in public})
    if sel['selector']!=digest(Path(nine_select.__file__)):
        raise ValueError('Selector differs from the registered run')
    grid = read(root,'grid')
    if (len(grid)!=len(GRID) or set(grid.code)!=set(GRID) or
            not np.allclose(grid.loss,(grid.none+grid.random+grid.reactive)/3,rtol=0,atol=1e-12)):
        raise ValueError('Incorrect nine-condition objective')
    pool = grid[grid.eligible].sort_values(['loss','code'])
    if (pool.iloc[0].code!=f['policy'] or
            any(pool.loc[pool.loss<=pool.loss.min()+float(e),'code'].tolist()!=names
                for e,names in sel['near'].items())):
        raise ValueError('Deployment or sensitivity set not reproducible')
    minima,limits = nine_select.thresholds(cfg,summary['calibration'])
    eligible = (grid.min_support>=minima)&(grid.min_rate>=limits[0])&(grid.max_rate<=limits[1])
    if not eligible.equals(grid.eligible):
        raise ValueError('Invalid eligibility flags')
    for k,expected in [('reactive',sel['third_column']),*sel['platform'].items()]:
        if pool.sort_values([k,'code']).iloc[0].code!=expected:
            raise ValueError('Comparator choice changed')
    means = read(root,'fixed_grid').sort_values(['sw','percent']).drop_duplicates('platform')
    if dict(zip(means.platform,means.percent))!=f['best_fixed']:
        raise ValueError('Incorrect fixed-probability control')
    val,core,subset,extra = nine_select.panels(cfg,sel)
    cells = read(root,'validation_cells')
    nine_select.complete(cells,dict(platform=PLATFORMS,target=nine_select.KEYS,code=core,
                                    condition=[a+j for a in 'ABC' for j in '123']))
    if not (cells.n==len(val)).all():
        raise ValueError('Unpaired validation cells')
    tab = read(root,'validation_grid').set_index('code').sort_index()
    np.testing.assert_allclose(cells.groupby('code').sw.mean(),tab.loss)
    if not tab.loc[f['policy'],'eligible']:
        raise ValueError('Primary failed validation')
    check_activity(read(root,'pilot_checks'))
    check_activity(read(root,'validation_checks'))
    pilot = nine_select.read_raw(root,'pilot')
    validate_panel(pilot,block(cfg,'pilot'),cfg['pilot'])
    plan = nine_plan.planning(pilot)
    if cfg['blocks']!=plan['blocks'] or cfg['offsets']!=plan['offsets']:
        raise ValueError('Seed addresses do not match plan')
    if dev:
        if studies.formal_plan(root)!=json.loads((root/'formal_plan.json').read_text()):
            raise ValueError('Changed formal budget or analysis plan')
        if set(read(root,'complexity').contrast)!=set(studies.DEVELOPMENT):
            raise ValueError('Incomplete development mechanisms')
    if full:
        expect(root,meta['raw'])
        nine_select.verify_lock(root,full=True)
        main = nine_select.read_raw(root,'validation')
        validate_panel(main,val,core)
        pd.testing.assert_frame_equal(nine_analysis.validation_cells(main,core),cells)
        tab = nine_select.ranking(main,core,*nine_select.thresholds(cfg,len(val)))
        pd.testing.assert_frame_equal(tab,read(root,'validation_grid'))
        if extra:
            validate_panel(nine_select.read_raw(root,'sensitivity'),subset,extra)
        if dev:
            frames = [read(root,k) for k in material.FILES]
            seeds = block(cfg,'development')
            material.check_material(frames,seeds)
            paired,radial = studies.probability_tables(frames[1],seeds)
            pd.testing.assert_frame_equal(paired,read(root,'history_probability'))
            pd.testing.assert_frame_equal(radial,read(root,'probability_radius'))
            phase_b.audit_prefix(frames[3],seeds,'ABC')
            selected = frames[1][(frames[1].arm=='C') &
                                 (frames[1].percent==frames[1].platform.map(f['best_fixed']))]
            keys = ['seed','platform','target']
            observed = frames[0][frames[0].condition=='BestFixed']
            pd.testing.assert_series_equal(selected.set_index(keys).sw.sort_index(),
                                           observed.set_index(keys).sw.sort_index())
    return summary


def develop(root,workers):
    check(root)
    if (root/'material.csv').exists():
        raise ValueError('Development results already exist')
    material.develop(root,workers)
    nine_analysis.development(root)
    cfg,f = frozen(root)
    nine_analysis.diagnostics(root,block(cfg,'development'),GRID[f['policy']],workers)
    finish(root,True)
    return check(root,require_dev=True)


def run(root,workers,development=True):
    if workers<1:
        raise ValueError('workers must be positive')
    root = Path(root)
    nine_plan.register(root,workers)
    nine_plan.calibrate(root,workers)
    nine_select.select(root,workers)
    nine_select.validate(root,workers)
    freeze(root)
    return develop(root,workers) if development else check(root)


def publish(root):
    summary = check(root,require_dev=True)
    PUBLISHED.mkdir(exist_ok=False)
    for name in (*ZERO_PUBLIC,*DEV_PUBLIC,'complete.json'):
        shutil.copyfile(root/name,PUBLISHED/name)
    if check(require_dev=True)!=summary:
        raise ValueError('Published run mismatch')
    return summary
