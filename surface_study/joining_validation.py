"""Paired control screen, cylinder, conserved volumetric material fractions.

Run from the repository root with python3 -m surface_study.joining_validation DEST --workers 4.
Each seed is a construction replicate. Freeze the existing 3 targets across pass
counts. Actions never affect routing in this screen. No learned PJ/PR models.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np
from .geometry import K, H, R, on_mold, walk, settle, hybrid_ids
from .density_screen import material_grid, density_error

PASSES = (4, 6, 8, 12)
ROUTES = ('M', 'Base', 'MaskOld')
TARGETS = ('angle_uniform', 'diagonal', 'checkerboard')
RULES = ('NoJoin', 'First', 'Spacing', 'Hybrid', 'All', 'Random10', 'Random50')
START = 157000
DRAWS = 16


@lru_cache(None)
def targets():
    f = Path(__file__).parent / 'data/density/target_examples.json'
    q = json.loads(f.read_text())['total_material_fractions']
    return np.array([q[k] for k in TARGETS])


def fixed_rules(h):
    pairs, first, spaced = set(), [], []
    marks = [[0, K] for _ in h.uv]
    coins = random.Random(h.seed + 2300000)
    small, half = [], []
    for n, c in enumerate(h.contacts):
        pair = tuple(sorted((c.i, c.j)))
        if pair not in pairs:
            first.append(n)
            pairs.add(pair)
        a = min(abs(c.a-x) for x in marks[c.i])/2
        b = min(abs(c.b-x) for x in marks[c.j])/2
        if min(a,b) >= 2 and max(a,b) >= 3:
            spaced.append(n)
            marks[c.i].append(c.a)
            marks[c.j].append(c.b)
        coin = coins.random()
        if coin < .1:
            small.append(n)
        if coin < .5:
            half.append(n)
    return dict(zip(RULES, ([], first, spaced, hybrid_ids(h), list(range(len(h.contacts))), small, half)))


def gate(h, j, sign):
    """Local design-only benchmark. Gate on the current mold sector, no solve."""
    delta = targets()[j, 0] - targets()[0, 0]
    return [n for n,c in enumerate(h.contacts)
            if sign*delta[c.u//9, c.v//(H//4)] > 0]


def evaluate(h, mold, ids):
    xyz = settle(mold[:, [0,-1]], h.contacts, ids)
    if not np.allclose(xyz[...,2], mold[...,2], rtol=0, atol=1e-9):
        raise ArithmeticError('Unexpected axial movement')
    m = material_grid(mold, xyz, (2,4,4))
    m /= m.sum()
    if np.max(np.abs(m.sum(axis=(0,1))-.25)) > 1e-9:
        raise ArithmeticError('Axial mass shifted')
    e = 50*np.abs(m-targets()).sum(axis=(1,2,3))
    return np.array([len(ids), 100*(m<1e-12).mean(), 100*m[0].sum(), *e]), m


def discrimination(mats, err):
    """Mean paired separation, and penalty for swapping diagonal and checker targets."""
    i = np.arange(3)
    a,b,c = mats
    wrong = (err[1,2]+err[2,1]-err[1,1]-err[2,2])/2
    same = (np.abs(err-err.min(axis=1)[:,None])<1e-9)
    return [np.mean(err[i,i]), density_error(b,c), wrong,
            100*np.mean(same[i,i]/same.sum(axis=1)), *err[i,i]]


def record(args):
    seed, passes, mode = args
    h = walk(seed, 'periodic', mode, passes=passes)
    mold = on_mold(h,'cylinder')
    tags = [seed, passes, mode, len(h.contacts)]
    cache = {}
    def get(ids):
        k = tuple(sorted(ids))
        if k not in cache:
            cache[k] = evaluate(h, mold, k)
        return cache[k]
    rules = fixed_rules(h)
    rows = [[*tags, name, *get(ids)[0]] for name,ids in rules.items()]
    extra = []
    if mode == 'M':
        # Define one common set for all targets. Equal simulation effort at each pass count.
        pool = [get(ids) for ids in rules.values()]
        for sign,name in ((1,'InnerGate'),(-1,'OuterGate')):
            chosen = [get(gate(h,j,sign)) for j in range(3)]
            pool.extend(chosen[1:])
            err = np.stack([r[0][3:] for r in chosen])
            extra.append([*tags, name, *discrimination([r[1] for r in chosen],err)])
        rng = random.Random(seed+8800000)
        events = range(len(h.contacts))
        for j in range(DRAWS):
            k = round((.1,.25,.5,.75)[j%4]*len(events))
            pool.append(get(rng.sample(events,k)))
        errors = np.stack([x[0][3:] for x in pool])
        opt = errors.argmin(axis=0)
        extra.append([*tags, 'OfflinePool', *discrimination([pool[o][1] for o in opt],errors[opt])])
        # Diagnostic only. Match the Hybrid clip count, average within each path.
        k = len(rules['Hybrid'])
        ref = np.mean([get(rng.sample(events,k))[0] for _ in range(4)], axis=0)
        rows.append([*tags, 'RandomK-Hybrid', *ref])
    return rows, extra


def run(dest, n, workers):
    dest.mkdir(exist_ok=True,parents=True)
    tags = ['seed','passes','route','contacts','rule']
    args = [(s,p,r) for s in range(START,START+n) for p in PASSES for r in ROUTES]
    with (dest/'paired.csv').open('w',newline='') as a, (dest/'pattern.csv').open('w',newline='') as b:
        pa,pb=csv.writer(a),csv.writer(b)
        pa.writerow([*tags,'clips','empty_pct','inner_pct',*TARGETS])
        pb.writerow([*tags,'mean_tv','output_distance','swap_penalty','recognition_pct',*TARGETS])
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i,(row,diagnostic) in enumerate(ex.map(record,args,chunksize=6)):
                pa.writerows(row)
                pb.writerows(diagnostic)
                if (i+1)%600==0:
                    print(i+1,'/',len(args),flush=True)
                    a.flush()
                    b.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--n',type=int,default=500)
    p.add_argument('--workers',type=int,default=4)
    opt=p.parse_args()
    run(opt.dest,opt.n,opt.workers)
