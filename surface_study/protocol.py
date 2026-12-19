"""Phase B design. No training, threshold or formal-test seed is run by this module."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .task import STREAMS, B, H, W, PASSES, REACH, SENSE, P_TURN
from .policy import Weights, DEFAULT_PAIR
from .targets import CONFIG
from .metrics import DEFAULT
from .target_design import audit_seeds, SURVEY, CHECK, digest, write, ROUTING
from .study import panel, save, KEYS, PLATFORMS
from .planning import power

# Coefficients for visible pressure, centered contraction, heading, slope, interaction, drift.
ROUTES = {
    'blind': (.5,0,.15,0,0,0),
    'level': (.5,.095,.15,0,0,0),
    'slope': (.5,0,.15,.09,0,0),
    'both': (.5,.095,.15,.09,0,0),
    'mixed': (.5,.095,.15,.09,.09,0),
    'reverse': (.5,.095,.15,-.09,0,0),
    'mild': (.5,.042,.10,.035,0,0),
    'sensitive': (.5,.15,.10,.025,0,0),
    'low': (.5,.06,.045,-.025,.06,0),
    'out': (.5,.065,.15,.045,0,.065),
    'in': (.5,.065,.15,.045,0,-.065),
    'gentle': (.5,.022,.15,.016,0,0),
    'inertia': (.5,.035,.2,-.035,0,0),
    'steer': (.5,.05,.2,0,0,0),
}
# Density, contraction, bias, unsigned angular slope, density interaction.
JOINS = {'blind':(1,0,.55,0,0), 'level':(1,.48,.55,0,0),
         'slope':(1,0,.55,.45,0), 'both':(1,.48,.55,.45,0),
         'mixed':(1,.48,.55,.45,.18), 'sparse':(1,.52,.18,0,0),
         'soft':(1,.20,.44,0,0), 'balanced':(1,.24,.68,0,0),
         'dense':(1,.72,1.,0,0), 'strong':(1,1.1,.35,0,0)}
# Retain every original policy, including all zero-state ablations.
# Test pressure scale on both reference target gains.
for _name in ('mild', 'gentle'):
    for _scale in (.25, .75):
        ROUTES[f'{_name}{int(100*_scale)}'] = (_scale, *ROUTES[_name][1:])
STATES = {'':(0.,0.)}
for _a in (-1,0,1):
    for _u in (-1,0,1):
        if _a or _u:
            STATES[f'_D{_a:+d}U{_u:+d}'] = (.4*_a,.4*_u)
GRID = {r+'-'+j+suffix: Weights(g,b,t,d,e,f,u,v,x,y,z,da,du)
        for r,(g,b,t,u,v,z) in ROUTES.items() for j,(d,e,f,x,y) in JOINS.items()
        for suffix,(da,du) in STATES.items() if not suffix or j in ('sparse','soft','balanced')}
PILOT = ['blind-blind','level-level','mixed-mixed','mild-sparse']
START = {k:100_000_000+10000*i for i,k in enumerate(
    ('pilot','calibration','validation','development','training','selection','test'))}


def pilot(root,workers):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    seeds = range(START['pilot'],START['pilot']+32)
    df = panel(seeds,{k:GRID[k] for k in PILOT},workers,'ABC')
    save(root,'pilot',df)
    return df

# Previous validation results informed the redesign and are never used for selection.
PREVIOUS_VALIDATION = (START['validation'],START['validation']+383)
PRIOR_BLOCKS = dict(c_only=PREVIOUS_VALIDATION,abc70=(100_070_000,100_070_383),
                    mechanism_comparison=(100_080_000,100_080_095))
# Pilot and calibration remain paired with the previous design. The other blocks are fresh.
for _index,_name in enumerate(('validation','development','training','selection','test')):
    START[_name] = 200_000_000+10000*_index
PREVIOUS_POLICY = 'mild-sparse_D-1U+1'
ARMS = 'ABC'
PRIMARY = {
    'self': {'A3':1,'B3':-1}, 'peer':{'B3':1,'C3':-1},
    'join_none':{'C1':1,'C3':-1}, 'join_random':{'C2':1,'C3':-1},
    'join_count':{'C3K':1,'C3':-1}, 'join_fixed':{'BestFixed':1,'C3':-1},
    'routing':{'B3':.5,'C3S':-.5,'B3F':.5,'C3':-.5},
    'joining':{'B3':.5,'B3F':-.5,'C3S':.5,'C3':-.5},
    'interaction':{'B3F':1,'C3':-1,'B3':-1,'C3S':1}}
PREDICT = {'PR':{'C3':1,'PR':-1},'PJ':{'C3':1,'PJ':-1},
           'combined':{'C3':1,'PR+PJ':-1},'PR_random':{'RandomIntervention':1,'PR':-1},
           'PJ_random':{'RandomK':1,'PJ':-1},'PJ_fixed':{'BestFixed':1,'PJ':-1},
           'synergy':{'PR':1,'PJ':1,'C3':-1,'PR+PJ':-1}}
VALIDATION = {'constraint':{'error_only':1,'shared':-1},
              'platform_specialization':{'error_only':1,'by_platform':-1},
              'target_specialization':{'error_only':1,'by_target':-1}}
MODERATORS = ['helices-uniform','two-single','large-small']
COMPLEXITY = ['self','peer','PR','PJ','combined']
LIMITS = dict(resultant=.15,kuiper=.25,clip_min=.05,clip_max=.95,
              radius_swap=0.,pattern_swap=0.)
SELECTION = dict(limits=LIMITS, calibration='C platform limits and active coefficients, A target response per platform',
                 arms=list(ARMS), target_only=dict(min_flip=.01, factors=['radius','pattern'],
                    clip_min=LIMITS['clip_min'],clip_max=LIMITS['clip_max'],
                    aggregation='flips over opportunities per platform and factor'),
                 previous_policy=PREVIOUS_POLICY, previous_blocks={k:list(v) for k,v in PRIOR_BLOCKS.items()},
                 validation='repeat A and C checks plus actual C routing and joining changes',
                 choose='minimize equal-weight SW over arms, platforms and tasks, then lexical id',
                 comparators=['error_only','by_platform','by_target','by_cell'],
                 best_fixed='per platform on C calibration, lower p wins ties',
                 target_k='descending centered contraction, ties by seeded random key',
                 sweep=list(range(0,101,10)), random_k_draws=4,
                 stability='mean within-cell sample SD and q90, paired seed bootstrap',
                 bootstrap_reps=4000,bootstrap_seed=180_000_000,
                 failure='stop on missing/duplicate or invalid outcomes; replay identical inputs',
                 weighting='mean draws within seed-cell, then equal cells within paired seed')


def streams(blocks):
    offsets = set(audit_seeds()) | {STREAMS[k] for k in ('PR_sample','PJ_sample','RandomK','TK')}
    # Keep all current addresses above even the largest reserved earlier stream.
    used = {SELECTION['bootstrap_seed']}
    old = {s+d for s in (*SURVEY,*CHECK) for d in audit_seeds()}
    for name,(a,b) in blocks.items():
        if a<100_000_000 or b<a or b-a>=10000:
            raise ValueError('Invalid block: '+name)
        for d in sorted(offsets):
            addresses = set(range(a+d,b+d+1))
            if not addresses.isdisjoint(used|old):
                raise ValueError('Random stream collision: '+name)
            used.update(addresses)
    return sorted(offsets)


def plan(df):
    from .study import complete
    complete(df,dict(seed=range(START['pilot'],START['pilot']+32),platform=PLATFORMS,
                     target=KEYS,arm=list('ABC'),condition=PILOT))
    v = df.pivot(index=['seed','platform','target'],columns=['arm','condition'],values='sw')
    valid = sum(v[a] for a in ARMS).groupby('seed').mean()/len(ARMS)
    paired = pd.concat([v.A-v.B,v.B-v.C,v.A-v.C],axis=1)
    shape = paired.groupby(['seed','target']).mean()
    pat = [shape.xs(a,level='target').to_numpy()+shape.xs(b,level='target').to_numpy()
           for a,b in zip(KEYS[:3],KEYS[3:])]
    proxy = [((pat[1]+pat[2])/2-pat[0])/2,(pat[2]-pat[1])/2]
    proxy.append(sum(shape.xs(b,level='target').to_numpy()-shape.xs(a,level='target').to_numpy()
                     for a,b in zip(KEYS[:3],KEYS[3:]))/3)
    s_shape = max(x.std(axis=0,ddof=1).max() for x in proxy)
    s_history = paired.groupby('seed').mean().std().max()
    s_valid = max((valid[k]-valid[j]).std() for k in valid for j in valid)
    # Planning assumptions are in R. No prediction policy has been trained.
    families = [('validation',s_valid,.003,len(VALIDATION),384),
                ('history',s_history,.002,len(PRIMARY),256),
                ('prediction_proxy',s_history,.002,len(PREDICT),256),
                ('complexity_proxy',s_shape,.004,len(MODERATORS)*len(COMPLEXITY),256)]
    rows = []
    for family,sd,effect,k,n in families:
        planning_sd = float(sd)*1.20
        while power(n,planning_sd,effect,.05,k)<.8:
            n += 16
            if n>=10000:
                raise ValueError('Planning exceeds reserved seed range')
        rows.append(dict(family=family,pilot_sd=float(sd),planning_sd=planning_sd,
                         effect=effect,comparisons=k,required_n=n,
                         power=float(power(n,planning_sd,effect,.05,k))))
    counts = dict(pilot=32,calibration=48,validation=rows[0]['required_n'],development=96,
                  training=1024,selection=128,test=max(r['required_n'] for r in rows[1:]))
    blocks = {k:[a,a+counts[k]-1] for k,a in START.items()}
    streams(dict(blocks, **PRIOR_BLOCKS))
    return dict(task=dict(robots=B,passes=PASSES,slots=W,steps=H,reach=REACH,sense=SENSE,
                          noise=P_TURN,routing=ROUTING,joint_state=['anchor_distance','4t(1-t)'],
                          radial_pair=list(DEFAULT_PAIR),targets=digest(CONFIG),metric=asdict(DEFAULT)),
                blocks=blocks,offsets=streams(blocks),streams=STREAMS,power=rows,alpha=.05,
                families=dict(validation=VALIDATION,history=PRIMARY,prediction=PREDICT,
                              complexity=COMPLEXITY,moderators=MODERATORS),
                selection=SELECTION,grid={k:asdict(w) for k,w in GRID.items()},pilot=PILOT)


def register(root):
    from .study import read
    root = Path(root)
    cfg = plan(read(root,'pilot'))
    cfg['pilot_hash'] = digest(root/'pilot.csv')
    write(root/'protocol.json',cfg)
    return cfg


def load(root):
    root = Path(root)
    cfg = json.loads((root/'protocol.json').read_text())
    if digest(root/'pilot.csv') != cfg['pilot_hash']:
        raise ValueError('Pilot changed')
    current = plan(pd.read_csv(root/'pilot.csv'))
    if any(cfg.get(key)!=v for key,v in current.items() if key!='power'):
        raise ValueError('Protocol changed')
    return cfg


def block(cfg,name):
    a,b = cfg['blocks'][name]
    return range(a,b+1)


def calibrate(root,workers):
    from .calibration_panel import evaluate_grid
    cfg = load(root)
    evaluate_grid(Path(root),block(cfg,'calibration'),workers)
