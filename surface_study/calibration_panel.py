"""Evaluate masked histories for every registered policy on the same calibration seeds."""
import numpy as np
import pandas as pd

from .study import DESIGNS, KEYS, PLATFORMS, OPPOSITE, NEIGHBORS, batch, panel, save, complete
from .policy import route, join, fields, joint_state
from .protocol import GRID
from .geometry import on_mold
from .density import release
from .metrics import score


def target_inputs(h,k):
    # A has no joint field. All counterfactual scores share the original own state.
    opts = [k,OPPOSITE[k],*NEIGHBORS[k]]
    uv = np.array([(c.u,c.v) for c in h.contacts],dtype=int).reshape(-1,2)
    d,g = np.array([fields(t) for t in opts]).transpose(1,0,2,3)[:,:,uv[:,0],uv[:,1]]
    state = [joint_state(c,int(h.uv[c.i,0,0])) for c in h.contacts]
    return d,g,*np.array(state).reshape(-1,2).T


def target_decisions(inputs,w):
    masks = w.joint_score(0.,*inputs)>0
    return (np.flatnonzero(masks[0]).tolist(),int(np.count_nonzero(masks[0]!=masks[1])),
            int(np.count_nonzero(masks[0]!=masks[2:])))


def masked_one(job):
    from .calibration import checked_join, prefix
    seed,b,arm = job
    rows = []
    for k in KEYS:
        paths,costs = {},{}
        for label,w in GRID.items():
            token = label.split('-',1)[0]
            if token not in paths:
                log = [] if arm=='A' else None
                h = route(seed,b,k,arm,w,audit=log)
                inputs,rr = None,()
                if arm=='A':
                    _,audit = checked_join(h,k,arm,w)
                    checks = prefix(h,k,arm,w,log,audit)
                    rr = (checks[0]['free'],checks[0]['rr_flips'],sum(t['rr_flips'] for t in checks[1:]))
                    inputs = target_inputs(h,k)
                paths[token] = h,on_mold(h,'cylinder'),h.uv.tobytes(),inputs,rr
            h,mold,key,inputs,rr = paths[token]
            if arm=='A':
                ids,*rj = target_decisions(inputs,w)
            else:
                ids,rj = join(h,k,arm,w),()
            ident = key,tuple(ids)
            if ident not in costs:
                costs[ident] = score(release(h,mold,ids),{k:DESIGNS[k]})[k]
            n = len(h.contacts)
            rows.append((seed,b,k,label,arm,costs[ident],n,len(ids),len(ids)/n if n else np.nan,*rr,*rj))
    cols = ['seed','platform','target','condition','arm','sw','crossings','joints','clip']
    if arm=='A':
        cols += ['free','rr_radius','rr_pattern','rj_radius','rj_pattern']
    return pd.DataFrame(rows,columns=cols)


def evaluate_grid(root,seeds,workers):
    save(root,'calibration',panel(seeds,GRID,workers))
    for arm in 'BA':
        jobs = [(s,b,arm) for s in seeds for b in PLATFORMS]
        data = pd.concat(batch(masked_one,jobs,workers),ignore_index=True)
        complete(data,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=[arm],condition=list(GRID)))
        save(root,'calibration_'+arm,data)
