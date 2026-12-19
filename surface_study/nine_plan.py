"""Register the linear controller, disjoint streams, screens and power before selection."""
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .policy import QUANTILE_OFFSET, DEFAULT_PAIR
from .task import B,H,W,PASSES,REACH,SENSE,P_TURN,STREAMS
from .study import KEYS, PLATFORMS, batch, complete
from .metrics import DEFAULT
from .targets import CONFIG
from .target_design import digest, write, ROUTING
from .protocol import streams, PRIMARY, PREDICT, COMPLEXITY, MODERATORS, block
from .nine_panel import SOURCE, GRID, run_panel, matrix, audit_one, ARMS
from .planning import power
from .validation import check as check_targets

VERSION = 'linear-nine-v1'
PILOT = ['R00J00','R06J06','R12J03','R18J09']
START = {name:500_000_000+i*10_000 for i,name in enumerate(
    ['pilot','calibration','validation','development','training','selection','test'])}
SELECTION = dict(objective='equal seeds and 108 platform/target/arm/join cells, then ascending code',
                 random_probability=.30,clip_limits=[.05,.95],min_support_fraction=.5,
                 clip_scope='per platform, target and history; reactive only',
                 epsilon=[.001,.002,.003],sensitivity_seeds=96,
                 sensitivity_rule='all near-optimal policies on first 96 paired validation seeds',
                 best_fixed='calibration C paths per platform, minimum SW then lower probability',
                 comparisons=['third_column','platform_specific'],
                 linear_state='per-pass paired quantile, short arc slots, signed RJ, absolute RR',
                 bootstrap_seed=180000000,bootstrap_reps=4000)
MODULES = ('geometry','policy','replay','targets','metrics','task','density','release',
           'controls','study','nine_panel','nine_plan','calibration','planning')


def metadata():
    return dict(version=VERSION,task=dict(robots=B,passes=PASSES,steps=H,slots=W,reach=REACH,
                sense=SENSE,noise=P_TURN,routing=ROUTING,pair=list(DEFAULT_PAIR),targets=digest(CONFIG),
                metric=asdict(DEFAULT)),grid_source=digest(SOURCE),
                grid={k:asdict(w) for k,w in GRID.items()},selection=SELECTION,
                pilot=PILOT,streams=dict(STREAMS,quantile=QUANTILE_OFFSET),
                families=dict(history=PRIMARY,prediction=PREDICT,complexity=COMPLEXITY,moderators=MODERATORS),
                inputs={x:digest(Path(__file__).with_name(x+'.py')) for x in MODULES})


def planning(df):
    ix,a,b,c = matrix(df,PILOT)
    x = pd.DataFrame((a+b+c)/3,index=ix).groupby('seed').mean()
    validation = max((x[i]-x[j]).std() for i,j in combinations(x,2))
    z = pd.DataFrame(c,index=ix)
    ar,br,cr = [z.xs(i,level='arm') for i in ARMS]
    diffs = pd.concat([ar-br,br-cr,ar-cr],axis=1,ignore_index=True)
    joins = pd.concat([pd.DataFrame(a-c,index=ix).xs('C',level='arm'),
                       pd.DataFrame(b-c,index=ix).xs('C',level='arm')],axis=1)
    history = max(diffs.groupby('seed').mean().std().max(),joins.groupby('seed').mean().std().max())
    k = [diffs.xs(t,level='target').groupby('seed').mean() for t in KEYS]
    u,s,t = [(k[i]+k[i+3])/2 for i in range(3)]
    contrasts = [(s+t)/2-u,t-s,sum(k[i+3]-k[i] for i in range(3))/3]
    spatial = max(q.std().max() for q in contrasts)
    rows = []
    for family,sd,delta,count,n in [('validation',validation,.003,3,384),
            ('history',history,.002,len(PRIMARY),256),('prediction_proxy',history,.002,len(PREDICT),256),
            ('complexity_proxy',spatial,.004,len(MODERATORS)*len(COMPLEXITY),256)]:
        sigma = float(sd)*1.20
        while power(n,sigma,delta,.05,count)<.80:
            n += 16
            if n>=10000:
                raise ValueError('Power exceeds allocated block')
        rows.append(dict(family=family,pilot_sd=float(sd),planning_sd=sigma,effect=delta,
                         comparisons=count,required_n=n,power=float(power(n,sigma,delta,.05,count))))
    counts = dict(pilot=32,calibration=48,validation=rows[0]['required_n'],development=96,
                  training=1024,selection=128,test=max(r['required_n'] for r in rows[1:]))
    blocks = {k:[a,a+counts[k]-1] for k,a in START.items()}
    offsets = sorted(set(streams(blocks))|{QUANTILE_OFFSET})
    addresses = {s+d for a,b in blocks.values() for s in range(a,b+1) for d in offsets}
    if len(addresses)!=sum(counts.values())*len(offsets) or min(addresses)<=420040383+max(offsets):
        raise ValueError('Overlapping streams or previous exploration')
    return dict(power=rows,blocks=blocks,offsets=offsets)


def check_activity(audit):
    if ((audit.free+audit.noise+audit.reach!=B*H*PASSES).any() or
            audit.loc[audit.arm=='A',['rr_memory','rj_memory']].to_numpy().any()):
        raise ValueError('Invalid permission or opportunity counts')
    grouped = audit.groupby('arm')[['rr_memory','rj_memory','rr_state','rj_state','rr_flips','rj_flips']].sum()
    if (grouped.loc[['B','C']]<=0).any().any() or (grouped.loc['A'].iloc[2:]<=0).any():
        raise ValueError('Missing decision response on probe panel')


def register(root,workers):
    check_targets()
    root.mkdir(exist_ok=False,parents=True)
    spec = metadata()
    write(root/'design.json',spec)
    seeds = range(START['pilot'],START['pilot']+32)
    df = run_panel(root,'pilot',seeds,PILOT,workers)
    # Every RR and RJ coefficient vector is exercised in this replay panel.
    trials = [(seeds[0],f'R{i:02d}J{i%12:02d}') for i in range(20)]
    audit = pd.DataFrame([x for group in batch(audit_one,trials,workers) for x in group])
    check_activity(audit)
    audit.to_csv(root/'pilot_checks.csv',index=False)
    plan = dict(**spec,**planning(df),pilot_files={k:digest(root/k) for k in
                ('design.json','pilot.csv.gz','pilot_checks.csv')})
    write(root/'protocol.json',plan)
    print('Registered',plan['blocks'],flush=True)
    return plan


def load(root):
    cfg = json.loads((root/'protocol.json').read_text())
    if any(cfg.get(k)!=v for k,v in metadata().items()) or any(
            digest(root/k)!=v for k,v in cfg['pilot_files'].items()):
        raise ValueError('Mismatched task, controller, evaluation code or pilot')
    return cfg


def calibrate(root,workers):
    cfg = load(root)
    return run_panel(root,'calibration',block(cfg,'calibration'),GRID,workers)
