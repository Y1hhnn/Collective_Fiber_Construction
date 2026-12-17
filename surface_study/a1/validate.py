"""Frozen A1 paired validation. A path may be reused across several clip replays."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from fiber.task import SENSE, P_TURN, INERTIA
from .model import (B, H, W, RATE, REACH, PLATFORMS, PASSES, CONDITIONS, TARGETS,
                    route, clip_ids, check_path, on_mold, targets, evaluate, performance)
from .develop import GAINS, DEV

HERE = Path(__file__).parent
METRICS = ['tv','swap',*TARGETS]
# The material and clip controls are path replays, not independent statistical units.
COMPARISONS = [('B','A'),('B_nojoin','A_nojoin'),('C','M_RJ'),('C','C_random'),
               ('C','C_nojoin'),('C','Base'),('C_random','B')]


def protocol():
    cfg = json.loads((HERE/'protocol.json').read_text())
    expected = dict(agents=B, passes=12, supported_passes=list(PASSES), slots=W, steps=H,
                    radius_slots=REACH, sense_slots=SENSE, noise=P_TURN, inertia=INERTIA,
                    platforms=list(PLATFORMS), target_order=list(TARGETS),
                    gain_grid=list(GAINS), random_join=RATE, rj_low_base_high=[0., RATE, 2*RATE])
    for k,v in expected.items():
        if cfg[k]!=v:
            raise ValueError('Protocol mismatch: '+k)
    data = (HERE.parent/cfg['target_file']).read_bytes()
    if hashlib.sha256(data).hexdigest()!=cfg['target_sha256']:
        raise ValueError('Target file changed')
    if cfg['rr_gain'] not in GAINS[1:]:
        raise ValueError('Invalid RR gain')
    ranges = cfg['seed_ranges_inclusive']
    if ranges['a1_development'] != [DEV.start, DEV.stop-1]:
        raise ValueError('Wrong development set')
    used = set()
    for a,b in ranges.values():
        # Tape(), heading shuffle, then crossing coin stream for up to 20 passes.
        shifts=[0,91301,2300000]+[400000*i for i in range(1,(B*max(PASSES)+11)//12)]
        for offset in shifts:
            seeds = set(range(a+offset,b+offset+1))
            if not seeds or seeds & used:
                raise ValueError('Split or stream overlap')
            used.update(seeds)
    return cfg


def paired(args):
    seed, platform, passes, gain = args
    paths, clips, rows, cells, diagnostics = {}, {}, [], [], []
    for condition, (mode, routing, rule) in CONDITIONS.items():
        field_group = []
        for name in TARGETS:
            # RR has no effect for the unmodulated target. Verify this separately in tests.
            angular = name if routing=='RR' and name!=TARGETS[0] else None
            key = (mode, angular)
            if key not in paths:
                kw = dict(target=angular,gain=gain) if angular is not None else {}
                h = route(seed,platform,mode,passes=passes,**kw)
                info = check_path(h,platform,passes)
                m = on_mold(h,'cylinder')
                length = float(np.linalg.norm(np.diff(m,axis=1),axis=-1).sum())
                paths[key] = h, m, info, length
            h, m, info, length = paths[key]
            ids = tuple(clip_ids(h,rule,name))
            if rule=='RJ' and name==TARGETS[0] and ids!=tuple(clip_ids(h,'random')):
                raise ArithmeticError('Unmodulated RJ changed')
            if (key,ids) not in clips:
                clips[key,ids] = evaluate(h,m,ids)[1]
            field = clips[key,ids]
            field_group.append(field)
            diagnostics.append(dict(seed=seed,platform=platform,passes=passes,condition=condition,
                                    target=name,route=mode+'_'+(angular or 'blind'),
                                    clips=len(ids),length=length,**info))
        perf = performance(field_group)
        if routing=='pressure' and rule!='RJ' and abs(perf['swap'])>1e-10:
            raise ArithmeticError('Blind policy responded to the design')
        rows.append(dict(seed=seed,platform=platform,passes=passes,condition=condition,**perf))
        cells.append(field_group)
    if not np.array_equal(paths['MaskOld',None][0].uv[:B], paths['M',None][0].uv[:B]):
        raise ArithmeticError('First-pass mask changed the route')
    if np.ptp([v[3] for v in paths.values()]) > 1e-10:
        raise ArithmeticError('Unequal material budget')
    return (rows, np.array(cells), diagnostics,
            np.array([v[0].uv for v in paths.values()],dtype=np.uint8),
            [key[0]+'_'+(key[1] or 'blind') for key in paths])


def interval(v):
    if len(v)<2 or not np.isfinite(v).all():
        raise ValueError('Unpaired or nonfinite sample')
    e = t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return dict(n=len(v),mean=v.mean(),lo=v.mean()-e,hi=v.mean()+e)


def summarize(scores, fields, diag, dest):
    keys = ['platform','condition']
    if scores.duplicated(['seed',*keys]).any() or len(scores)!=len(fields):
        raise ValueError('Duplicate or incomplete collection')
    summary = scores.groupby(keys)[METRICS].mean()
    summary.to_csv(dest/'means.csv',float_format='%.8f')
    tests=[]
    for platform in PLATFORMS:
        slab = scores.loc[scores.platform==platform]
        for metric in ('tv','swap'):
            wide = slab.pivot(index='seed',columns='condition',values=metric)
            for a,b in COMPARISONS:
                tests.append(dict(platform=platform,metric=metric,comparison=a+' - '+b,
                                  **interval(wide[a]-wide[b])))
    pd.DataFrame(tests).to_csv(dest/'contrasts.csv',index=False,float_format='%.8f')
    # Marginal support observed on held-out trajectories. No claim of joint feasibility.
    ranges = []
    for platform in PLATFORMS:
        all_m = fields[scores.platform==platform]
        for j,name in enumerate(TARGETS):
            by_policy = all_m[:, j]
            current = fields[(scores.platform==platform)&(scores.condition=='C'),j]
            for cell in np.ndindex(2,4,4):
                goal = targets()[(j,*cell)]*100
                vals = by_policy[(slice(None),*cell)]*100
                actual = current[(slice(None),*cell)]*100
                ranges.append(dict(platform=platform,target=name,r=cell[0],azimuth=cell[1],
                                   height=cell[2],goal=goal,observed_min=vals.min(),
                                   observed_max=vals.max(),C_mean=actual.mean(),
                                   C_min=actual.min(),C_max=actual.max(),
                                   covered=vals.min()<=goal<=vals.max(),
                                   C_covered=actual.min()<=goal<=actual.max()))
    pd.DataFrame(ranges).to_csv(dest/'support.csv',index=False,float_format='%.8f')
    check = diag.groupby('platform').agg(max_reach=('max_reach','max'),max_seams=('seams','max'),
                                          shortest=('length','min'),longest=('length','max'))
    if check.loc['fixed','max_reach']>REACH or check.longest.max()-check.shortest.min()>1e-9:
        raise ArithmeticError('Invalid reach or material length')
    print(summary.round(4).to_string())
    print(check.to_string())


def run(dest, workers=5):
    cfg = protocol()
    first,last = cfg['seed_ranges_inclusive']['a1_validation']
    seeds = range(first,last+1)
    args = [(s,p,cfg['passes'],cfg['rr_gain']) for s in seeds for p in PLATFORMS]
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    batches, fields, diagnostics, paths = [], [], [], []
    route_names = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scores,mass,details,uv,names in pool.map(paired,args,chunksize=3):
            if route_names is not None and route_names!=names:
                raise ValueError('Inconsistent trajectory indexing')
            route_names=names
            batches.extend(scores)
            fields.append(mass)
            diagnostics.extend(details)
            paths.append(uv)
    scores = pd.DataFrame(batches)
    diag = pd.DataFrame(diagnostics)
    fields = np.concatenate(fields)
    if len(scores)!=len(args)*len(CONDITIONS) or len(diag)!=3*len(scores):
        raise ValueError('Missing trials')
    summarize(scores,fields,diag,dest)
    scores.to_csv(dest/'scores.csv',index=False,float_format='%.10f')
    diag.to_csv(dest/'diagnostics.csv',index=False,float_format='%.10f')
    np.savez_compressed(dest/'runs.npz', shares=fields, uv=np.stack(paths),
                        seed=scores.seed.to_numpy(), platform=scores.platform.to_numpy(dtype=str),
                        condition=scores.condition.to_numpy(dtype=str), passes=cfg['passes'],
                        targets=TARGETS,route_names=route_names,route_seeds=[s for s,*_ in args],
                        route_platforms=[p for _,p,*_ in args])
    print('validated',len(args),'platform-seed pairs and',len(scores),'condition rows')
