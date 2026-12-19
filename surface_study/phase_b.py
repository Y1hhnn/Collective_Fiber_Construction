"""Reproduce, validate and publish only calibration, validation and development outputs."""
import json
from pathlib import Path
import numpy as np
from dataclasses import asdict
from .validation import check as check_tasks
from .target_design import write, digest
from .protocol import (pilot, register, calibrate, block, GRID, PRIMARY,
                       VALIDATION, streams, SELECTION)
from .study import KEYS, PLATFORMS, NEIGHBORS, OPPOSITE, read, complete
from .calibration import select, validate, fine_check, choose, gate, DEPLOYS, masked_data, target_rates
from .material import develop, check_material, frozen, FILES, ALL, CORE
from .report import summaries
from .task import B,H,PASSES
from .controls import PERCENT

PUBLISHED = Path(__file__).parent/'data'/'phase_b'
PUBLIC = ('protocol.json','selected.json','frozen.json',*(
    f+'.csv' for f in ['grid','grid_platform','fixed_grid','sensitivity','validation_cells',
    'history_sensitivity','deployment','deployment_effects','swaps','fine_response','cells',
    'performance','stability','effects','auxiliary','complexity','probability','radial']))
RAW = tuple(f+'.csv' for f in ['pilot','calibration','calibration_A','calibration_B',
                               'arm_validation','target_prefix','target_rates','target_sensitivity',
                               'fixed_runs','validation',
                               'validation_prefix','fine_replay',*FILES])


def audit_prefix(df,seeds,arms):
    expected = [(a,k,alt) for a in arms for k in KEYS for alt in [OPPOSITE[k],*NEIGHBORS[k]]]
    a = df.copy()
    a['change'] = a.arm+'-'+a.target+'-'+a.alternate
    complete(a,dict(seed=seeds,platform=PLATFORMS,change=['-'.join(e) for e in expected]))
    if (not (a.reach+a.noise+a.free==B*PASSES*H).all()
        or (a.rr_flips>a.free).any() or (a.rj_flips>a.contacts).any()
        or not np.isfinite(a.select_dtypes('number')).all().all()):
        raise ValueError('Invalid prefix audit')


def audit_raw(root):
    cfg,f = frozen(root)
    cal = read(root,'calibration')
    complete(cal,dict(seed=block(cfg,'calibration'),platform=PLATFORMS,target=KEYS,
                      arm=['C'],condition=list(GRID)))
    selected = json.loads((root/'selected.json').read_text())
    if choose(cal,*masked_data(root,block(cfg,'calibration')))[2] != selected['deploy']:
        raise ValueError('Deployment cannot be reproduced')
    fixed = read(root,'fixed_runs')
    complete(fixed,dict(seed=block(cfg,'calibration'),platform=PLATFORMS,target=KEYS,percent=PERCENT))
    means = fixed.groupby(['platform','percent'],as_index=False).sw.mean()
    best = means.sort_values(['sw','percent']).drop_duplicates('platform')
    if dict(zip(best.platform,best.percent))!=f['best_fixed']:
        raise ValueError('Fixed probability mismatch')
    val,prefix = read(root,'validation'),read(root,'validation_prefix')
    seeds = block(cfg,'validation')
    complete(val,dict(seed=seeds,platform=PLATFORMS,target=KEYS,condition=DEPLOYS))
    audit_prefix(prefix,seeds,'C')
    gate(val,prefix,target_rates(read(root,'arm_validation'),read(root,'target_prefix')))
    fine = read(root,'fine_replay')
    complete(fine,dict(seed=seeds,platform=PLATFORMS,target=KEYS))
    ix = ['seed','platform','target']
    if not np.allclose(fine.set_index(ix).sw.sort_index(),
                       val[val.condition=='shared'].set_index(ix).fine.sort_index(),rtol=0,atol=1e-10):
        raise ValueError('Fine replay does not match')
    frames = [read(root,k) for k in FILES]
    seeds = block(cfg,'development')
    check_material(frames,seeds)
    audit_prefix(frames[3],seeds,'ABC')
    rows,sweep,_,_,draws = frames
    for a in 'ABC':
        v = draws[draws.arm==a].groupby(ix)
        ids = rows[rows.condition==a+'3'].set_index(ix).joints.sort_index()
        actual = rows[rows.condition==a+'3K'].set_index(ix).sw.sort_index()
        if (not np.allclose(actual,v.sw.mean().sort_index(),atol=1e-10,rtol=0)
                or not np.array_equal(ids,v.joints.min().sort_index())
                or not np.array_equal(ids,v.joints.max().sort_index())):
            raise ValueError('Invalid count-matched draws')
    for b,p in f['best_fixed'].items():
        selected_rows = rows[(rows.platform==b)&(rows.condition=='BestFixed')]
        control = sweep[(sweep.platform==b)&(sweep.arm=='C')&(sweep.percent==p)]
        if not np.allclose(selected_rows.sw,control.sw,rtol=0,atol=1e-10):
            raise ValueError('Incorrect fixed schedule')


def audit_public(root):
    cfg,sel,f = [json.loads((root/(k+'.json')).read_text()) for k in ('protocol','selected','frozen')]
    from .targets import CONFIG
    if (cfg['task']['targets']!=digest(CONFIG) or cfg['offsets']!=streams(cfg['blocks'])
        or cfg['selection']!=SELECTION or cfg['families']['history']!=PRIMARY
        or cfg['families']['validation']!=VALIDATION or f['validated']!={b:True for b in PLATFORMS}
        or f['policy']!=sel['shared'] or f['weights']!=cfg['grid'][f['policy']]
        or f['best_fixed']!=sel['best_fixed'] or cfg['grid']!={k:asdict(v) for k,v in GRID.items()}):
        raise ValueError('Published design is inconsistent')
    for record in (sel,f):
        for file,sha in record['files'].items():
            if file in PUBLIC and digest(root/file)!=sha:
                raise ValueError('Locked file changed: '+file)
    grid = read(root,'grid')
    best = grid[grid.eligible].sort_values(['sw','condition']).iloc[0]
    if best.condition!=f['policy'] or len(grid)!=len(GRID):
        raise ValueError('Incorrect selected policy')
    common = dict(platform=PLATFORMS,target=KEYS)
    for table,conditions,split in [('validation_cells',DEPLOYS,'validation'),('cells',ALL,'development')]:
        df = read(root,table)
        complete(df,dict(**common,condition=conditions))
        if not (df.n==len(block(cfg,split))).all() or not (df.sd>=0).all():
            raise ValueError('Missing cells or invalid dispersion')
    dev = len(block(cfg,'development'))
    return dict(policy=f['policy'],eligible=int(grid.eligible.sum()),candidates=len(grid),
                pilot=len(block(cfg,'pilot')),calibration=len(block(cfg,'calibration')),
                validation=len(block(cfg,'validation')),development=dev,
                paths=dev*len(PLATFORMS)*len(KEYS)*3,
                core=dev*len(PLATFORMS)*len(KEYS)*len(CORE),
                test_reserved=len(block(cfg,'test')))


def finish(root):
    root = Path(root)
    audit_raw(root)
    record = audit_public(root)
    write(root/'complete.json',dict(summary=record,
          published={k:digest(root/k) for k in PUBLIC},raw={k:digest(root/k) for k in RAW}))
    return record


def check(root=None):
    full = root is not None
    root = Path(root) if full else PUBLISHED
    manifest = json.loads((root/'complete.json').read_text())
    def verify_files(key,names,verify_digest):
        if set(manifest[key])!=set(names):
            raise ValueError('Incomplete file set')
        if verify_digest:
            for f in names:
                if digest(root/f)!=manifest[key][f]:
                    raise ValueError('Changed file: '+f)
    verify_files('published',PUBLIC,True)
    # A different protocol can have a different raw schema. Identify it first.
    record = audit_public(root)
    verify_files('raw',RAW,full)
    if full:
        audit_raw(root)
    if record!=manifest['summary']:
        raise ValueError('Incorrect totals')
    return record


def run(root,workers):
    if workers<1:
        raise ValueError('workers must be positive')
    check_tasks()
    pilot(root,workers)
    register(root)
    calibrate(root,workers)
    select(root,workers)
    validate(root,workers)
    fine_check(root,workers)
    develop(root,workers)
    summaries(root)
    return finish(root)
