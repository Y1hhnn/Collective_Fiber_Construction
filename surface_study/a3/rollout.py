"""Prediction replaces the local action only outside the model's dead band."""
from dataclasses import replace
import random
import numpy as np

from ..a1.model import (PLATFORMS,TARGETS,reactive,clip_ids,on_mold,evaluate,performance)
from .local import steer
from .trials import run_path,coupled_rj,pj_features


def reroute(seed,platform,rr,policy):
    counts = [0,0]
    def choose(i,p,r,x,band,anchor,home,pref,seen,default):
        features = steer(x,band,r,p,anchor,home,pref,seen,rr.contrast)
        move = policy.act(features,default,-1,1)
        counts[0] += 1
        counts[1] += int(move!=default)
        return move
    return run_path(seed,platform,rr,choose), counts


def rejoin(h,signs,reference,policy):
    chosen = set(reference)
    return [i for i,c in enumerate(h.contacts)
            if policy.act(pj_features(h,c,signs),i in chosen,True,False)]


def paired_random(h,k,draws):
    rng = random.Random(34_000_000+h.seed)
    return [sorted(rng.sample(range(len(h.contacts)),k)) for _ in range(draws)]


def grid(args):
    """Each arm changes one policy. Tune on closed-loop mean TV across six designs."""
    seed,platform,gain,policies,thresholds = args
    rows = []
    for j,target in enumerate(TARGETS):
        rr = reactive(target,gain)
        h = run_path(seed,platform,rr)
        mold = on_mold(h,'cylinder')
        ids = clip_ids(h,'RJ',target)
        base = evaluate(h,mold,ids)[0][3+j]
        for kind in ('PR','PJ'):
            for k,value in enumerate(thresholds[kind]):
                policy = replace(policies[kind],threshold=value)
                if kind=='PR':
                    new,(available,changed) = reroute(seed,platform,rr,policy)
                    clips = coupled_rj(h,new,rr.contrast)
                    geom = on_mold(new,'cylinder')
                else:
                    new,geom = h,mold
                    clips = rejoin(h,rr.contrast,ids,policy)
                    available,changed = len(h.contacts),len(set(clips)^set(ids))
                tv = evaluate(new,geom,clips)[0][3+j]
                rows.append(dict(seed=seed,platform=platform,target=target,kind=kind,
                                 index=k,threshold=value,tv=tv,baseline=base,delta=tv-base,
                                 changed=changed,eligible=available))
    return rows


def closed(args):
    """C and E share the same path, as do D and F. RandomK matches E per target."""
    seed,platform,gain,policies,draws = args
    fields, diagnostics = {},[]
    for target in TARGETS:
        rr = reactive(target,gain)
        c = run_path(seed,platform,rr)
        d,(eligible,changed) = reroute(seed,platform,rr,policies['PR'])
        if not np.array_equal(c.times,d.times):
            raise ArithmeticError('Changed exogenous clock')
        c_mold,d_mold = on_mold(c,'cylinder'),on_mold(d,'cylinder')
        rj = clip_ids(c,'RJ',target)
        d_rj = coupled_rj(c,d,rr.contrast)
        pj = rejoin(c,rr.contrast,rj,policies['PJ'])
        f_pj = rejoin(d,rr.contrast,d_rj,policies['PJ'])
        def add(condition,h,mold,ids,pr,pj_count):
            mass = evaluate(h,mold,ids)[1]
            fields.setdefault(condition,[]).append(mass)
            diagnostics.append(dict(seed=seed,platform=platform,target=target,condition=condition,
                crossings=len(h.contacts),clips=len(ids),pr_eligible=eligible if pr else 0,
                pr_changed=changed if pr else 0,pj_changed=pj_count))
        add('C',c,c_mold,rj,False,0)
        add('D',d,d_mold,d_rj,True,0)
        add('E',c,c_mold,pj,False,len(set(pj)^set(rj)))
        add('F',d,d_mold,f_pj,True,len(set(f_pj)^set(d_rj)))
        add('NoJoin',c,c_mold,[],False,0)
        add('Random30',c,c_mold,clip_ids(c,'random'),False,0)
        for n,ids in enumerate(paired_random(c,len(pj),draws)):
            add('RandomK'+str(n),c,c_mold,ids,False,0)
    rows = []
    for name,group in fields.items():
        rows.append(dict(seed=seed,platform=platform,condition=name,**performance(group)))
    return rows,diagnostics
