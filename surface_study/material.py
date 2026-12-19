"""Studies I and II. Reuse paths and clips without changing any physical arrival."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from .controls import PERCENT, DRAWS, coins, paired_random, target_matched
from .policy import route
from .geometry import on_mold
from .density import release
from .task import PLATFORMS
from .metrics import DEFAULT
from .targets import envelope
from .study import DESIGNS, KEYS, batch, measure, save, complete
from .protocol import GRID, block
from .target_design import digest
from .calibration import (locked, checked_join, prefix, path_signature, compare_paths,
                          sensitivity)

CORE = [a+str(j) for a in 'ABC' for j in (1,2,3)] + ['B3F','C3S']
MATCH = [a+'3'+j for a in 'ABC' for j in ('K','TK')]
ALL = [*CORE,*MATCH,'BestFixed']


def frozen(root):
    root = Path(root)
    cfg,sel = locked(root)
    f = json.loads((root/'frozen.json').read_text())
    if (any(digest(root/k)!=v for k,v in f['files'].items())
            or f['weights']!=sel['weights'] or f['policy']!=sel['shared']
            or f['best_fixed']!=sel['best_fixed'] or f['targets']!=cfg['task']['targets']
            or f['validated']!={p:True for p in PLATFORMS}):
        raise ValueError('Invalid shared-policy freeze')
    return cfg,f


def one(job,*,measure=measure):
    seed,f = job
    if 'version' in f:
        from .nine_plan import VERSION
        from .policy import LinearWeights
        if f['version']!=VERSION:
            raise ValueError('Unknown material policy version')
        w = LinearWeights(**f['weights'])
    else:
        w = GRID[f['policy']]
    rows,sweeps,profiles,all_checks,draws = [],[],[],[],[]
    for b,arm in product(PLATFORMS,'ABC'):
        checks,paths = [],{}
        for k,q in DESIGNS.items():
            meta = dict(seed=seed,platform=b,target=k)
            log = []
            h = route(seed,b,k,arm,w,audit=log)
            ids,audit = checked_join(h,k,arm,w)
            checks.extend(prefix(h,k,arm,w,log,audit))
            paths[k] = path_signature(h,ids)
            mold,u = on_mold(h,'cylinder'),coins(h)
            nc = len(h.contacts)
            def evaluate(picked, fine=True, cross=False):
                if len(set(picked))!=len(picked) or any(i<0 or i>=nc for i in picked):
                    raise ValueError('Illegal joint selection')
                mat = release(h,mold,picked)
                return mat,measure(mat,k,nc,len(picked),cross=cross,fine=fine)
            mat,vals = evaluate(ids,cross="version" in f)
            rows.append(dict(**meta,condition=arm+'3',**vals))
            # IC uses the very same IA material after release, with no further build.
            radii = np.linalg.norm(mat.sections(DEFAULT.h),axis=2)
            for ht,r in zip(DEFAULT.h,radii):
                profiles.append(dict(**meta,condition=arm+'3',h=ht,m=r.mean(),spread=r.std(),
                                     expected_m=1-envelope(ht)*(1-q.m),expected_spread=q.pooled_std(ht)))
            if arm!='A':
                alternate = 'C' if arm=='B' else 'B'
                alt,_ = checked_join(h,k,alternate,w)
                name = 'B3F' if arm=='B' else 'C3S'
                rows.append(dict(**meta,condition=name,**evaluate(alt)[1]))
            for p in PERCENT:
                best = arm=='C' and f['best_fixed'][b]==p
                picked = np.flatnonzero(u<p/100).tolist()
                _,metrics = evaluate(picked,p in (0,30) or best)
                sweeps.append(dict(**meta,arm=arm,percent=p,**metrics))
                if p in (0,30):
                    rows.append(dict(**meta,condition=arm+('1' if p==0 else '2'),**metrics))
                if best:
                    rows.append(dict(**meta,condition='BestFixed',**metrics))
            group = []
            for i,picked in enumerate(paired_random(h,len(ids),DRAWS)):
                metrics = evaluate(picked)[1]
                draws.append(dict(**meta,arm=arm,draw=i,**metrics))
                group.append(metrics)
            rows.append(dict(**meta,condition=arm+'3K',
                             **{x:np.mean([v[x] for v in group]) for x in group[0]}))
            tk = target_matched(h,k,len(ids))
            rows.append(dict(**meta,condition=arm+'3TK',**evaluate(tk)[1]))
        compare_paths(checks,paths)
        all_checks.extend(dict(seed=seed,platform=b,**r) for r in checks)
    return rows,sweeps,profiles,all_checks,draws


def check_material(frames,seeds):
    rows,sweep,profiles,audit,draws = frames
    common = dict(seed=seeds,platform=PLATFORMS,target=KEYS)
    complete(rows,dict(**common,condition=ALL))
    complete(sweep,dict(**common,arm=list('ABC'),percent=PERCENT))
    complete(profiles,dict(**common,condition=['A3','B3','C3'],h=sorted(profiles.h.unique())))
    if not np.allclose(np.sort(profiles.h.unique()),DEFAULT.h,atol=1.e-10):
        raise ValueError('Wrong profile heights')
    complete(draws,dict(**common,arm=list('ABC'),draw=range(DRAWS)))
    if not np.isfinite(rows[['sw','fine','joints','crossings']]).all().all():
        raise ValueError('Nonfinite study outcome')
    indexed = rows.pivot(index=list(common),columns='condition',values='joints')
    for a in 'ABC':
        for suffix in ('K','TK'):
            if not indexed[a+'3'].equals(indexed[a+'3'+suffix]):
                raise ValueError('Mismatched number of clips')
        for p,suffix in ((0,'1'),(30,'2')):
            expected = sweep[(sweep.arm==a)&(sweep.percent==p)].set_index(list(common)).sw
            actual = rows[rows.condition==a+suffix].set_index(list(common)).sw
            if not np.allclose(expected.sort_index(),actual.sort_index(),atol=1e-12,rtol=0):
                raise ValueError('Inconsistent probability replay')
    return True


FILES = ['material','sweep','profiles','history_prefix','draws']


def develop(root,workers):
    if (Path(root)/'design.json').exists():
        from .nine import frozen as nine_frozen
        cfg,f = nine_frozen(root)
    else:
        cfg,f = frozen(root)
    seeds = block(cfg,'development')
    groups = [[] for _ in FILES]
    for result in batch(one,[(s,f) for s in seeds],workers):
        for group,vals in zip(groups,result):
            group.extend(vals)
    frames = list(map(pd.DataFrame,groups))
    for tag,df in zip(FILES,frames):
        save(root,tag,df)
    check_material(frames,seeds)
    save(root,'history_sensitivity',sensitivity(frames[3]))
