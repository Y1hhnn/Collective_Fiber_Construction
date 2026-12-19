"""Paired calibration panels with physical-path reuse and explicit logical cells."""
from collections import defaultdict
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .controls import coins, PERCENT
from .density import release
from .geometry import on_mold
from .metrics import score
from .policy import LinearWeights, join, route
from .study import DESIGNS, KEYS, PLATFORMS, batch, complete, measure
from .calibration import checked_join, prefix

SOURCE = Path(__file__).parent/'config'/'linear_grid.json'
INDEX = ['seed','platform','target','arm']
ARMS = list('ABC')


def grid():
    src = json.loads(SOURCE.read_text())
    return {r+j: LinearWeights(a['pressure'],a['demand'],a['inertia'],a['slope'],
                               a['error'],a['drift'],b['bias'],b['demand'],b['slope'],
                               b['error'],b['density'])
            for r,a in src['rr'].items() for j,b in src['rj'].items()}


GRID = grid()


def groups(codes):
    g = defaultdict(list)
    for name in sorted(codes):
        g[name[:3]].append(name)
    return dict(g)


def simulate(job):
    seed, codes, detail = job
    rows = []
    for rr, names in groups(codes).items():
        for b,arm,k in product(PLATFORMS,ARMS,KEYS):
            h = route(seed,b,k,arm,GRID[names[0]])
            mold = on_mold(h,'cylinder')
            n = len(h.contacts)
            # The release solver has no influence on future RR actions.
            choices = {rr+'-1':[], rr+'-2':np.flatnonzero(coins(h)<.30).tolist()}
            choices.update((code,join(h,k,arm,GRID[code])) for code in names)
            for code,ids in choices.items():
                mat = release(h,mold,ids)
                if code in detail:
                    vals = measure(mat,k,n,len(ids),cross=True)
                else:
                    vals = dict(sw=score(mat,{k:DESIGNS[k]})[k],crossings=n,joints=len(ids),
                                clip=len(ids)/n if n else np.nan)
                rows.append(dict(seed=seed,platform=b,target=k,arm=arm,code=code,**vals))
    return pd.DataFrame(rows)


def validate_panel(df,seeds,codes):
    keys = list(codes)+[r+j for r in groups(codes) for j in ('-1','-2')]
    complete(df,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=ARMS,code=keys))
    if (not np.isfinite(df[['joints','crossings']]).all().all() or
            (df.joints<0).any() or (df.joints>df.crossings).any() or
            df.loc[df.code.str.endswith('-1'),'joints'].any() or
            not np.allclose(df['clip'],df.joints/df.crossings,equal_nan=True)):
        raise ValueError('Inconsistent clip counts')
    nc = df.groupby([*INDEX,df.code.str[:3].rename('routing')]).crossings
    if not (nc.nunique()==1).all():
        raise ValueError('Joining changed path contacts')


def run_panel(root,name,seeds,codes,workers,detail=()):
    print(name,len(seeds),'seeds',len(codes),'policies',flush=True)
    start = time.monotonic()
    tasks = [(s,list(codes),set(detail)) for s in seeds]
    frame = pd.concat(batch(simulate,tasks,workers),ignore_index=True)
    validate_panel(frame,seeds,codes)
    frame.to_csv(root/(name+'.csv.gz'),index=False,
                 compression=dict(method='gzip',compresslevel=1,mtime=0))
    print(name,len(frame),'releases',round(time.monotonic()-start,1),'seconds',flush=True)
    return frame


def matrix(df,codes):
    """Each column is a candidate. Each row is one paired seed/platform/target/arm."""
    z = df.pivot(index=INDEX,columns='code',values='sw')
    names = list(codes)
    reactive = z[names].to_numpy()
    a,b = [z[[n[:3]+suffix for n in names]].to_numpy() for suffix in ('-1','-2')]
    if not np.isfinite([a,b,reactive]).all():
        raise ValueError('Incomplete nine-condition scores')
    return z.index,a,b,reactive


def aggregate(cube):
    """Reference reducer, with the final three axes corresponding to target, arm and joining."""
    if cube.shape[-4:]!=(2,6,3,3) or not np.isfinite(cube).all():
        raise ValueError('Expected complete 2 x 6 x 3 x 3 panel')
    return cube.mean(axis=(-4,-3,-2,-1))


def ranking(df,codes,minimum,limits):
    index,a,b,c = matrix(df,codes)
    names = list(codes)
    tab = pd.DataFrame(dict(code=names,none=a.mean(0),random=b.mean(0),reactive=c.mean(0)))
    tab['loss'] = (tab.none+tab.random+tab.reactive)/3
    direct = aggregate(np.stack([a,b,c],axis=-1).transpose(1,0,2).reshape(len(names),-1,2,6,3,3))
    np.testing.assert_allclose(direct.mean(1),tab.loss,rtol=0,atol=1e-12)
    clip = df[df.code.isin(names)].groupby(['code','platform','target','arm'])['clip'].agg(['mean','count'])
    cells = clip.groupby(level=0)
    tab['min_rate'] = tab.code.map(cells['mean'].min())
    tab['max_rate'] = tab.code.map(cells['mean'].max())
    tab['min_support'] = tab.code.map(cells['count'].min())
    tab['eligible'] = ((tab.min_support>=minimum)&(tab.min_rate>=limits[0])&(tab.max_rate<=limits[1]))
    for plat in PLATFORMS:
        tab[plat] = ((a+b+c)/3)[index.get_level_values('platform')==plat].mean(0)
    return tab.sort_values(['loss','code']).reset_index(drop=True)


def fixed_one(job):
    seed,code = job
    rows = []
    for b,k in product(PLATFORMS,KEYS):
        h = route(seed,b,k,'C',GRID[code])
        mold,u = on_mold(h,'cylinder'),coins(h)
        for pct in PERCENT:
            ids = np.flatnonzero(u<pct/100).tolist()
            sw = score(release(h,mold,ids),{k:DESIGNS[k]})[k]
            rows.append((seed,b,k,pct,sw))
    return rows


def audit_one(job):
    seed,code = job
    w = GRID[code]
    rows = []
    for b,arm,k in product(PLATFORMS,ARMS,KEYS):
        log = []
        h = route(seed,b,k,arm,w,audit=log)
        ids,audit = checked_join(h,k,arm,w)
        checks = prefix(h,k,arm,w,log,audit)
        rows.extend(dict(seed=seed,code=code,platform=b,**r) for r in checks)
    return rows
