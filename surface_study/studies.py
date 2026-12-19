"""Analysis amendment after development, before training and formal testing.

Keep the calibration protocol and its seed allocation intact. Only the unused
formal block can expand. Study I and II share one paired construction panel.
"""
import json
import numpy as np
import pandas as pd

from .analysis import estimate
from .controls import PERCENT
from .nine_panel import matrix
from .nine_select import read_raw
from .planning import power
from .protocol import PRIMARY, PREDICT, MODERATORS, streams
from .study import DESIGNS, KEYS, PLATFORMS, complete
from .target_design import digest

HISTORY = {k: PRIMARY[k] for k in ('self','peer')}
JOINING = {'physical': {'C1':1,'C2':-1}, 'reactive': PRIMARY['join_random']}
PREDICTION = {k: PREDICT[k] for k in ('PR','PJ','combined')}
DEVELOPMENT = {**HISTORY, **JOINING}
MECHANISMS = {**DEVELOPMENT, **PREDICTION}
SECTIONS = {'IA':['self','peer'], 'IB':['routing','joining','interaction'],
            'IIC':['join_none','join_random','join_fixed'], 'IID':['join_count']}


def formal_plan(root):
    """Recompute the three target contrasts for the two added joining effects."""
    cfg = json.loads((root/'protocol.json').read_text())
    pilot = read_raw(root,'pilot')
    ix,a,b,c = matrix(pilot,cfg['pilot'])
    deviations = {}
    for name,values in [('physical',a-b),('reactive',b-c)]:
        frame = pd.DataFrame(values,index=ix).xs('C',level='arm')
        k = [frame.xs(t,level='target').groupby('seed').mean() for t in KEYS]
        u,s,t = [(k[i]+k[i+3])/2 for i in range(3)]
        contrasts = [(s+t)/2-u,t-s,sum(k[i+3]-k[i] for i in range(3))/3]
        deviations[name] = float(max(x.std().max() for x in contrasts))
    original = next(row for row in cfg['power'] if row['family']=='complexity_proxy')
    comparisons = len(MECHANISMS)*len(MODERATORS)
    pilot_sd = max(original['pilot_sd'],*deviations.values())
    sigma,delta = 1.20*pilot_sd,original['effect']
    n = 256
    while power(n,sigma,delta,.05,comparisons)<.80:
        n += 16
        if n>=10000:
            raise ValueError('Formal sample size exceeds the available seed block')
    updated = dict(family='complexity_proxy',pilot_sd=pilot_sd,planning_sd=sigma,
                   effect=delta,comparisons=comparisons,required_n=n,
                   power=power(n,sigma,delta,.05,comparisons))
    budget = [updated if item==original else item for item in cfg['power']]
    blocks = cfg['blocks'].copy()
    start,end = blocks['test']
    size = max(end-start+1,*(r['required_n'] for r in budget if r['family']!='validation'))
    blocks['test'] = [start,start+size-1]
    offsets = sorted(set(streams(blocks))|{cfg['streams']['quantile']})
    addresses = [(a+d,b+d) for a,b in blocks.values() for d in offsets]
    ordered = sorted(addresses)
    if offsets!=cfg['offsets'] or any(b>=c for (_,b),(c,_) in zip(ordered,ordered[1:])):
        raise ValueError('Formal extension overlaps another stream')
    families = dict(cfg['families'],complexity=list(MECHANISMS))
    return dict(version='three-studies-v1',timing='after development, before formal tests',
                sources={k:digest(root/k) for k in ('protocol.json','frozen.json','pilot.csv.gz')},
                sections=SECTIONS,mechanisms=MECHANISMS,families=families,
                IIB='descriptive paired gains at each probability and changes from zero',
                probabilities=list(PERCENT),joining_pilot_max_sd=deviations,
                blocks=blocks,offsets=offsets,power=budget)


def probability_tables(sweep,seeds):
    """Pair across arms and probabilities before computing uncertainty across seeds."""
    complete(sweep,dict(seed=seeds,platform=PLATFORMS,target=KEYS,
                        arm=list('ABC'),percent=PERCENT))
    if not np.isfinite(sweep[['sw','crossings','joints']]).all().all():
        raise ValueError('Incomplete joining inputs')
    paths = sweep.sort_values('percent').groupby(['seed','platform','target','arm'])
    if ((paths.crossings.nunique()!=1).any() or (paths.joints.diff()<0).any()
        or sweep.loc[sweep.percent==0,'joints'].any()
        or (sweep.loc[sweep.percent==100,'joints']!=sweep.loc[sweep.percent==100,'crossings']).any()):
        raise ValueError('Probability sweep must reuse crossings and nested clip sets')
    levels = sweep.assign(radius=sweep.target.map({k:t.m for k,t in DESIGNS.items()}))
    keys = ['platform','arm','radius','percent']
    by_task = levels.groupby(keys+['target'],as_index=False).agg(
        sw=('sw','mean'),sd=('sw','std'),q90=('sw',lambda x:x.quantile(.9)),
        joints=('joints','mean'),crossings=('crossings','mean'))
    radial = by_task.groupby(keys,as_index=False)[['sw','sd','q90','joints','crossings']].mean()
    x = sweep.pivot(index=['seed','platform','target'],columns=['arm','percent'],values='sw')
    rows = []
    for platform in ['pooled',*PLATFORMS]:
        values = x if platform=='pooled' else x.xs(platform,level='platform')
        means = values.groupby('seed').mean()
        for label,i,j in [('self','A','B'),('peer','B','C')]:
            gains = means[i]-means[j]
            for pct in PERCENT:
                point = estimate(gains[pct])
                change = estimate(gains[pct]-gains[0])
                rows.append(dict(platform=platform,contrast=label,percent=pct,n=point['n'],
                                 mean=point['mean'],lo=point['lo'],hi=point['hi'],
                                 change=change['mean'],change_lo=change['lo'],change_hi=change['hi']))
    return pd.DataFrame(rows),radial
