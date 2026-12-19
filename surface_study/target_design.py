"""Paired feasibility screening, selection and independent verification on the cylinder."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .task import PLATFORMS, PASSES, B, W, H, STREAMS, TAPE_SIZE
from .targets import TargetDistribution, TURNS, envelope
from .probes import settings, scan, build, stats, STATS, HEIGHTS

ROUTING = dict(reservation=False, pressure_exponent=2)
SURVEY = range(520000, 520096)
CHECK = range(580000, 580096)
# Fixed study design chosen after the exploratory comparison. Recheck it on fresh seeds.
MAIN_DESIGN = (.60,.75,.16,.04)


def audit_seeds():
    offsets = [STREAMS['joining']]
    for j in range((B*PASSES+TAPE_SIZE-1)//TAPE_SIZE):
        base = j*STREAMS['tape_block']
        offsets.extend([base, base+STREAMS['heading']])
    addresses = [s+d for s in [*SURVEY, *CHECK, *range(540000,540096), *range(560000,560096)] for d in offsets]
    if len(addresses) != len(set(addresses)):
        raise ValueError('Overlapping seed streams')
    return offsets


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def survey(folder, workers):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    offsets = audit_seeds()
    write(folder/'survey.json', dict(routing=ROUTING, seeds=[SURVEY.start, SURVEY.stop-1], offsets=offsets,
                                     platforms=PLATFORMS, stats=STATS, probes=[asdict(x) for x in settings()]))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(scan, product(SURVEY, PLATFORMS)), 1):
            rows.append(row)
            if i % 24 == 0:
                print('survey', i//2, '/', len(SURVEY), flush=True)
    data = np.asarray(rows).reshape(len(SURVEY), len(PLATFORMS), len(settings()), len(STATS))
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite survey')
    np.savez_compressed(folder/'survey.npz', seeds=list(SURVEY), data=data)


M_GRID = tuple(i/1000 for i in range(400, 801, 25))
S_GRID = tuple(i/100 for i in range(4, 25))
A_GRID = tuple(i/100 for i in range(2, 13, 2))
TOL = np.array([.035, .030])
MIN_GAP = .10
BASE = settings()


def csv(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder/(name+'.csv'), index=False, float_format='%.10g')


def choose(data, *, design=MAIN_DESIGN):
    """Select shared geometric targets using only paired screening seeds."""
    means = data.mean(0)
    turns = np.array([p.turns for p in BASE])
    unif = np.flatnonzero(turns == 0)
    first = {n: np.flatnonzero(turns == n)[::2] for n in (1, 2)}
    assert all(BASE[i+1] == BASE[i].reverse() for ids in first.values() for i in ids)
    # Compare the two empirical moments jointly, including the angular variance.
    def candidates(platform, m, s, a, n):
        sd = np.hypot(s, a/np.sqrt(2)) if n else s
        x = means[platform]
        error = np.abs(x[:, :2] - [m, sd])/TOL
        ok = error.max(1) <= 1
        if n == 0:
            pool = unif[ok[unif]]
            if len(pool):
                i = pool[np.argmin((error[pool]**2).sum(1))]
                return int(i), None
        else:
            block = first[n]
            pool = block[ok[block] & ok[block+1]]
            if len(pool):
                effect = (x[pool, 3+n] - x[pool+1, 3+n])/2
                j = np.argmax(abs(effect))
                return int(pool[j]+(effect[j] < 0)), float(abs(effect[j]))
        return None

    scan_rows, options = [], []
    for a, s in product(A_GRID, S_GRID):
        valid = {}
        for m in M_GRID:
            picks = {(k, n): candidates(k, m, s, a, n) for k, n in product(range(len(PLATFORMS)), range(3))}
            if None in picks.values():
                continue
            valid[m] = picks
        for small, large in product(valid, repeat=2):
            if large-small < MIN_GAP-1e-9:
                continue
            minimum = {n: min(valid[m][k, n][1] for m, k in product((small, large), range(2)))
                       for n in (1, 2)}
            row = dict(small=small, large=large, sigma=s, amplitude=a, min_single=minimum[1],
                       min_two=minimum[2], supported=minimum[1] >= a and minimum[2] > 0)
            scan_rows.append(row)
            if row['supported']:
                options.append(((a, minimum[2], minimum[1], large-small),
                                row, (valid[small], valid[large])))
    if design is not None:
        options = [item for item in options if tuple(item[1][k] for k in
                   ('small','large','sigma','amplitude'))==design]
    if not options:
        raise ValueError('No design supported by the survey')
    _, winner, chosen = max(options, key=lambda x: x[0])
    tasks, probes = {}, {b:{} for b in PLATFORMS}
    for scale, pick in zip(('small', 'large'), chosen):
        for name, n in TURNS.items():
            key = 'T'+str(len(tasks)+1)
            target = TargetDistribution(winner[scale], winner['sigma'], winner['amplitude'], name)
            tasks[key] = target.parameters()
            for k, platform in enumerate(PLATFORMS):
                probes[platform][key] = pick[k, n][0]
    return tasks, probes, scan_rows, winner


def freeze(folder):
    folder = Path(folder)
    spec = json.loads((folder/'survey.json').read_text())
    if spec.get('routing') != ROUTING or spec['probes'] != [asdict(x) for x in BASE] or spec['offsets'] != audit_seeds():
        raise ValueError('Survey definition changed')
    with np.load(folder/'survey.npz', allow_pickle=False) as f:
        if not np.array_equal(f['seeds'], list(SURVEY)):
            raise ValueError('Wrong survey block')
        data = f['data']
    if data.shape != (len(SURVEY), len(PLATFORMS), len(BASE), len(STATS)) or not np.isfinite(data).all():
        raise ValueError('Incomplete survey')
    tasks, choices, scan_rows, winner = choose(data)
    csv(folder, 'candidates', scan_rows)
    summary = []
    for k, b in enumerate(PLATFORMS):
        for i, p in enumerate(BASE):
            x = data[:, k, i]
            summary.append(dict(platform=b, probe=i, **asdict(p), **dict(zip(STATS, x.mean(0))),
                                m05=np.quantile(x[:, 0], .05), m95=np.quantile(x[:, 0], .95),
                                s05=np.quantile(x[:, 1], .05), s95=np.quantile(x[:, 1], .95)))
    csv(folder, 'probes', summary)
    cfg = dict(model='conditional-beta-cylinder', robots=B, passes=PASSES, slots=W, steps=H,
               platforms=PLATFORMS, targets=tasks)
    write(folder/'targets.json', cfg)
    inputs = ('survey.json', 'survey.npz', 'candidates.csv', 'probes.csv', 'targets.json')
    lock = dict(survey=[SURVEY.start, SURVEY.stop-1], check=[CHECK.start, CHECK.stop-1],
                tolerance=TOL.tolist(), min_gap=MIN_GAP, grid=dict(m=M_GRID, sigma=S_GRID, amplitude=A_GRID),
                design=list(MAIN_DESIGN), selected=winner, probes=choices, files={name:digest(folder/name) for name in inputs})
    write(folder/'selection.json', lock)
    return lock


def load_lock(folder):
    from .targets import targets
    folder = Path(folder)
    lock = json.loads((folder/'selection.json').read_text())
    if any(digest(folder/name) != sha for name, sha in lock['files'].items()):
        raise ValueError('Input changed after selection')
    with np.load(folder/'survey.npz', allow_pickle=False) as d:
        tasks, probes, _, winner = choose(d['data'])
    designs = targets(folder/'targets.json')
    if (lock.get('design') != list(MAIN_DESIGN) or probes != lock['probes'] or winner != lock['selected'] or
            tasks != {k:t.parameters() for k,t in designs.items()} or
            lock['check'] != [CHECK.start, CHECK.stop-1]):
        raise ValueError('Selection does not reproduce from the survey')
    return lock, designs


def check_one(job):
    """Replay the fixed choices and both orientations of the amplitude sweep."""
    from .metrics import score, diagnostics, swap_penalty
    seed, b, picks, designs = job
    rows, sweep, profiles, swaps = [], [], [], []
    cache, errors = {}, {}
    for key, target in designs.items():
        probe = BASE[picks[key]]
        n = TURNS[target.pattern]
        for a in ((0., *A_GRID) if n else (0.,)):
            ratio = a/target.amplitude if n else 0.
            rule = replace(probe, modulation=probe.modulation*ratio, steering=probe.steering*ratio)
            goal = TargetDistribution(target.m, target.sigma, a, target.pattern)
            main = a == target.amplitude
            meta = dict(seed=seed, platform=b, target=key, pattern=target.pattern, goal=target.m, amplitude=a)
            material, nc, nj = build(seed, b, rule, cache)
            values = diagnostics(material, goal)
            values.update(crossings=nc, joints=nj)
            if main:
                errors[key] = score(material, designs)
                sw = errors[key][key]
                radii = np.linalg.norm(material.sections(HEIGHTS), axis=2)
                for h, r in zip(HEIGHTS, radii):
                    profiles.append(dict(**meta, h=h, mean=r.mean(), spread=r.std(),
                                         expected_mean=1-envelope(h)*(1-goal.m),
                                         expected_spread=goal.pooled_std(h)))
            else:
                sw = score(material, {'q': goal})['q']
            values['sw'] = sw
            values['in_band'] = float(np.all(np.abs(np.array([values['m']-goal.m,
                                                               values['spread']-goal.pooled_std(.5)])) <= TOL))
            if n:
                rev = TargetDistribution(goal.m, goal.sigma, a, goal.pattern, np.pi)
                other, _, _ = build(seed, b, rule.reverse(), cache)
                counter = score(other, {'base': goal, 'reverse': rev})
                gap = swap_penalty(sw, score(material, {'rev': rev})['rev'], counter['base'], counter['reverse'])
                effect = (stats(material, nc, nj)[3+n] - stats(other, 0, 0)[3+n])/2
                sweep.append(dict(**meta, **values, response=effect, reversal=gap, positive=float(effect>0),
                                  reverse_m=np.linalg.norm(other.sections(.5)[0], axis=1).mean()))
            if main:
                rows.append(dict(**meta, **values))
    for i, (x, q) in enumerate(designs.items()):
        for y, t in list(designs.items())[i+1:]:
            if q.pattern != t.pattern and q.m != t.m:
                continue
            delta = swap_penalty(errors[x][x], errors[x][y], errors[y][x], errors[y][y])
            swaps.append(dict(seed=seed, platform=b, left=x, right=y,
                              factor='radius' if q.pattern == t.pattern else 'pattern', swap=delta))
    return rows, sweep, profiles, swaps


def summarize(frame, groups, metrics):
    from scipy.stats import t
    g = frame.groupby(groups, sort=True)
    mean = g[metrics].mean()
    n = g.seed.nunique()
    if not (n == g.size()).all() or not (n == len(CHECK)).all():
        raise ValueError('Every statistic must use one paired value per seed')
    half = g[metrics].std().mul(t.ppf(.975,len(CHECK)-1)/np.sqrt(len(CHECK)))
    out = mean.copy()
    for v in sorted(set(['sw','response','reversal','swap','m','spread']).intersection(metrics)):
        out[v+'_lo'] = mean[v]-half[v]
        out[v+'_hi'] = mean[v]+half[v]
    out['n'] = n
    return out.reset_index()


def verify(folder, workers):
    folder = Path(folder)
    lock, designs = load_lock(folder)
    groups = [[] for _ in range(4)]
    jobs = [(s, b, lock['probes'][b], designs) for s,b in product(CHECK, PLATFORMS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, outputs in enumerate(pool.map(check_one, jobs), 1):
            for group, results in zip(groups, outputs):
                group.extend(results)
            if i % 24 == 0:
                print('check', i//2, '/', len(CHECK), flush=True)
    dims = ['platform','target','pattern','goal','amplitude']
    for items, name, cols, metrics in zip(groups, ['verification','amplitudes','profiles','swaps'],
            [dims, dims, dims+['h'], ['platform','factor','left','right']],
            [['m','spread','in_band','radius_mae','spread_mae','pattern_error','sw','crossings','joints'],
             ['m','spread','response','reversal','positive','reverse_m','sw'],
             ['mean','spread','expected_mean','expected_spread'], ['swap']]):
        df = pd.DataFrame(items)
        if not np.isfinite(df[metrics]).all().all():
            raise ValueError('Nonfinite check outputs')
        csv(folder, 'raw_'+name, df)
        csv(folder, name, summarize(df, cols, metrics))
