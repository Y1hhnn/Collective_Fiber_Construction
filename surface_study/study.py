"""Shared per-construction measurements for calibration and material experiments."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from .density import release
from .geometry import on_mold
from .metrics import DEFAULT, diagnostics, score, Resolution
from .policy import route, join
from .targets import targets, TAU
from .task import PLATFORMS

DESIGNS = targets()
KEYS = list(DESIGNS)
CELLS = list(product(PLATFORMS, KEYS))
OPPOSITE = {x: KEYS[(i+3)%6] for i,x in enumerate(KEYS)}
NEIGHBORS = {x: [y for y in KEYS if DESIGNS[x].m == DESIGNS[y].m and y != x] for x in KEYS}
FINE = Resolution(48,32,96,32)
MEASURES = ['sw','resultant','kuiper','m','spread','radius_mae','spread_mae','pattern_error',
            'crossings','joints','clip','no_clip','all_clip','hit']


def angular(xy):
    """Mean first resultant and Kuiper distance across sections, with equal span weights."""
    theta = np.arctan2(xy[...,1],xy[...,0])
    u = np.sort(theta/TAU,axis=1)
    n = u.shape[1]
    dev = u - np.arange(n)/n
    concentration = np.hypot(np.cos(theta).mean(1),np.sin(theta).mean(1))
    return dict(resultant=concentration.mean(),kuiper=(np.ptp(dev,axis=1)+1/n).mean())


def measure(mat, key, nc, nj, *, cross=False, fine=False):
    q = DESIGNS[key]
    out = diagnostics(mat,q)
    out.update(angular(mat.sections(DEFAULT.h)))
    out.update(crossings=nc,joints=nj,clip=nj/nc if nc else np.nan,
               no_clip=int(nj==0),all_clip=int(nj==nc and nc>0),
               hit=int(abs(out['m']-q.m)<=.035 and abs(out['spread']-q.pooled_std(.5))<=.030))
    others = [OPPOSITE[key],*NEIGHBORS[key]] if cross else []
    costs = score(mat,{a:DESIGNS[a] for a in [key,*others]})
    out['sw'] = costs[key]
    if cross:
        out['radius_swap'] = costs[others[0]]-costs[key]
        out['pattern_swap'] = np.mean([costs[t]-costs[key] for t in others[1:]])
        # Average the two directed differences within a pair to obtain the swap penalty.
        out.update({'cost_'+k:costs.get(k,np.nan) for k in KEYS})
    if fine:
        out['fine'] = score(mat,{key:q},FINE)[key]
    return out


def batch(worker, jobs, workers):
    if workers < 1:
        raise ValueError('workers must be positive')
    jobs = list(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(worker,jobs),1):
            if i%16==0 or i==len(jobs):
                print(worker.__name__, i, '/', len(jobs),flush=True)
            yield result


def save(folder,name,df):
    df.to_csv(Path(folder)/(name+'.csv'),index=False,float_format='%.12g')


def read(folder,name):
    return pd.read_csv(Path(folder)/(name+'.csv'))


def complete(df, axes):
    expected = pd.MultiIndex.from_product(axes.values(),names=axes)
    found = pd.MultiIndex.from_frame(df[list(axes)])
    if found.has_duplicates or len(found)!=len(expected) or not found.isin(expected).all():
        raise ValueError('Incomplete or duplicate pairs for '+str(list(axes)))
    if 'sw' in df and not np.isfinite(df.sw.to_numpy()).all():
        raise ValueError('Invalid score')


def curves(x):
    return x.groupby(['platform','target','condition'],as_index=False).agg(
        **{k:(k,'mean') for k in MEASURES},n=('seed','size'),sd=('sw','std'),
        q90=('sw',lambda a:np.quantile(a,.9)),n_clip=('clip','count'))


def evaluate(job):
    seed,grid,arms = job
    rows = []
    for (b,k),arm in product(CELLS,arms):
        paths = {}
        for label,w in grid.items():
            token = (w.gamma_r,w.beta_r,w.b_r,w.gradient_r,w.interact_r,w.drift_r)
            if token not in paths:
                h = route(seed,b,k,arm,w)
                paths[token] = h,on_mold(h,'cylinder')
            h,mold = paths[token]
            ids = join(h,k,arm,w)
            mat = release(h,mold,ids)
            rows.append(dict(seed=seed,platform=b,target=k,condition=label,arm=arm,
                             **measure(mat,k,len(h.contacts),len(ids),cross=True)))
    return rows


def panel(seeds,grid,workers,arms='C'):
    jobs = [(s,grid,arms) for s in seeds]
    df = pd.DataFrame([r for group in batch(evaluate,jobs,workers) for r in group])
    complete(df,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=list(arms),condition=list(grid)))
    return df
