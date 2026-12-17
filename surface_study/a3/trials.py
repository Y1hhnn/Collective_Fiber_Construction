"""Construct paired local decisions by causal replay of the asynchronous C policy."""
import random

import numpy as np

from ..a1.model import (B,H,W,PLATFORMS,RATE,TARGETS,check_path,clip_ids,evaluate,
                        on_mold,reactive)
from ..geometry import walk
from ..joining_rate import coins
from .local import steer, fasten

N_PJ = 4
PASSES = 12


def run_path(seed,platform,rr,choose=None):
    h = walk(seed,'periodic','M',passes=PASSES,platform=platform,bonus=rr,choose=choose)
    check_path(h,platform,PASSES)
    return h


def event(c):
    # Identity of the two crossing deposition steps, independent of event rank.
    return c.i,c.a,c.j,c.b


def coupled_rj(reference, other, signs):
    """Common uniforms for retained contact addresses. Fresh uniforms for new contacts.

    Reference C uses the exact A1 coin tape. This offline pairing never supplies
    any trajectory, future event or reference action to an online predictor.
    """
    old = dict(zip(map(event,reference.contacts),coins(reference)))
    if len(old)!=len(reference.contacts):
        raise ValueError('Duplicate crossing address')
    # Draw a replacement by address, keeping shared new events paired across replays.
    chosen = []
    for n,c in enumerate(other.contacts):
        u = old.get(event(c))
        if u is None:
            key = ((c.i*49+c.a)*48+c.j)*49+c.b
            u = random.Random((31_000_000+reference.seed)*10_000_000+key).random()
        if u < RATE*(1+signs[c.u//9][c.v//6]):
            chosen.append(n)
    return chosen


def pj_features(h,c,signs):
    # Restrict reads to the robot's own anchors, known when contact c is detected.
    return fasten(c.u,c.v,c.a//2,c.i//B,c.slope,c.count,
                  int(h.uv[c.i,0,0]),int(h.uv[c.i%B,0,0]),signs)


def alternate(seed,platform,rr,h,address,choice):
    """Replay the common prefix including queued moves, then replace exactly one decision."""
    calls = []
    def override(i,p,r,x,band,anchor,home,pref,seen,s):
        if address==(i,p,r):
            calls.append(s)
            return choice
        return s
    alt = run_path(seed,platform,rr,override)
    if len(calls)!=1 or not np.array_equal(h.times,alt.times):
        raise ArithmeticError('Lost intervention or changed clock')
    i,p,r = address
    # The departure time at a ring includes the one-unit dwell before reversal.
    start = h.times[:,:-1].copy()
    start[:,H::H] += 1
    mask = (start<start[i,p*H+r]).reshape(B,PASSES,H).transpose(1,0,2).reshape(-1,H)
    if not np.array_equal(h.uv[:,1:,0][mask],alt.uv[:,1:,0][mask]):
        raise ArithmeticError('Changed a pre-intervention action')
    k = p*B+i
    if (alt.uv[k,r+1,0]-alt.uv[k,r,0])%W!=choice%W:
        raise ArithmeticError('Failed to apply the intervention')
    return alt


def labels(seed,platform,target,gain):
    j = TARGETS.index(target)
    rr = reactive(target,gain)
    # Instruments record local inputs, never change the controller.
    eligible = []
    def capture(i,p,r,x,band,anchor,home,pref,seen,s):
        eligible.append(((i,p,r),s,(x,band,r,p,anchor,home,pref,seen)))
        return s
    h = run_path(seed,platform,rr,capture)
    if not eligible or not h.contacts:
        raise ValueError('No eligible decision for this seed')
    mold = on_mold(h,'cylinder')
    ids = clip_ids(h,'RJ',target)
    base = evaluate(h,mold,ids)[0][3+j]
    shared = dict(seed=seed,platform=platform,target=target,baseline=base,
                  eligible=len(eligible),crossings=len(h.contacts))
    def sample(kind,key,first,value,features):
        a,b = (base,value) if first else (value,base)
        return dict(**shared,kind=kind,address='-'.join(map(str,key)),first=int(first),
                    delta=a-b,other=value,**{f'x{i}':v for i,v in enumerate(features)})
    # Both PR directions are feasible and tied on the hard occupancy rule.
    address,s,obs = random.Random(32_000_000+seed).choice(eligible)
    alt = alternate(seed,platform,rr,h,address,-s)
    picked = coupled_rj(h,alt,rr.contrast)
    tv = evaluate(alt,on_mold(alt,'cylinder'),picked)[0][3+j]
    rows = [sample('PR',address,s==-1,tv,steer(*obs,rr.contrast))]
    # RJ has no history-dependent input. Toggling a clip leaves all other decisions intact.
    selected = set(ids)
    draws = random.Random(33_000_000+seed).sample(range(len(h.contacts)),N_PJ)
    for n in draws:
        c = h.contacts[n]
        tv = evaluate(h,mold,sorted(selected^{n}))[0][3+j]
        rows.append(sample('PJ',event(c),n in selected,tv,pj_features(h,c,rr.contrast)))
    return rows


def batch(args):
    seed,gain = args
    return [row for p in PLATFORMS for t in TARGETS for row in labels(seed,p,t,gain)]
