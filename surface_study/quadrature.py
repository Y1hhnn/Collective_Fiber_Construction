"""Exact block evaluation of the frozen sliced-W1 metric for the dense replay grid."""
from functools import lru_cache

import numpy as np

from .metrics import projected, reference, distance, DEFAULT
from .study import measure as original_measure, FINE, DESIGNS


@lru_cache(maxsize=16)
def blocks(target,grid,n):
    # One observed quantile corresponds to k consecutive reference values.
    ref = reference(target,grid).reshape(-1,grid.angles*grid.quantiles//n)
    return ref,ref.mean(axis=1),ref[:,0].copy(),ref[:,-1].copy()


def score(material,targets,grid=DEFAULT):
    proj = projected(material.sections(grid.h),grid)
    n = proj.shape[-1]
    if grid.angles*grid.quantiles % n:
        return {name: distance(proj,reference(t,grid)) for name,t in targets.items()}
    actual = proj.ravel()
    out = {}
    for name,t in targets.items():
        ref,avg,lo,hi = blocks(t,grid,n)
        # Outside the block's range every residual has the same sign.
        costs = np.abs(actual-avg)
        inside = np.flatnonzero((actual>lo)&(actual<hi))
        costs[inside] = np.abs(ref[inside]-actual[inside,None]).mean(axis=1)
        out[name] = float(costs.mean())
    return out


def measure(mat,key,nc,nj,*,cross=False,fine=False):
    result = original_measure(mat,key,nc,nj,cross=cross)
    if fine:
        result['fine'] = score(mat,{key:DESIGNS[key]},FINE)[key]
    return result
