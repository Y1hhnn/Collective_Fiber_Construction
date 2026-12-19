"""One shared local model per decision, with seed-isolated fits and deployment selection."""
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from . import nine
from .policy import LinearWeights
from .prediction import route, join
from .prediction import Policy, labels, fit, score, SAMPLES_PER_PATH, predict_route, predict_join
from .protocol import block
from .study import CELLS, KEYS, PLATFORMS, batch, complete, read, save
from .target_design import digest, write

PR = ('offset home heading turn edge balance side local gradient level_turn level_offset '
      'level_balance level_edge step_offset step_turn step_heading step_balance lap_offset '
      'lap_balance end_offset end_balance count_offset count_heading offset_abs_offset '
      'edge_abs_offset gradient_step gradient_count heading_abs_offset balance_abs_offset '
      'turn_abs_home pressure_lr error_abs_lr gradient_mean heading_error').split()
PJ = ('density demand score step lap distance end density_sq abs_demand demand_density '
      'demand_distance demand_end density_distance density_lap density_end distance_sq '
      'end_distance step_distance step_density error gradient_abs').split()
FEATURES = {'PR':PR,'PJ':PJ}
QUANTILES = [.5,.9,.98,.995,.999]
PENALTY = .1
CONTROL = 'RandomIntervention'
TOL = 1e-12
BUNDLE = nine.PUBLISHED


def baseline():
    nine.check(require_dev=True)
    cfg,f = nine.frozen(BUNDLE)
    amended = json.loads((BUNDLE/'formal_plan.json').read_text())
    if cfg['grid'][f['policy']]!=f['weights'] or f['name']!='C3':
        raise ValueError('Expected frozen shared C3')
    return {**cfg,**amended},f


def plan():
    cfg,f = baseline()
    return dict(version=cfg['version'],mechanisms=cfg['mechanisms'],blocks=cfg['blocks'],families=cfg['families'],baseline=f['name'],policy=f['policy'],
                weights=f['weights'],best_fixed=f['best_fixed'],features=FEATURES,penalty=PENALTY,
                samples=SAMPLES_PER_PATH,quantiles=QUANTILES,
                implementation={k:digest(Path(__file__).with_name(k+'.py')) for k in ['training','prediction']},
                threshold='smallest selection SW among active training cutoffs, tie by lower quantile',
                random_route='selection changes per platform, four-pass stage and default direction',
                sign_epsilon=TOL,inputs={name:digest(BUNDLE/name) for name in
                                        ['protocol.json','formal_plan.json','frozen.json','complete.json']})


def examples(job):
    seed,w = job
    return [r for b,k in CELLS for r in labels(seed,b,k,w)]


def verify_labels(rows,seeds):
    counts = Counter()
    addresses = set()
    for r in rows:
        kind = r['kind']
        address = (r['seed'],r['platform'],r['target'],kind)
        key = address+(str(r['key']),)
        if key in addresses:
            raise ValueError('Duplicate intervention')
        addresses.add(key)
        counts[address]+=1
        expected = (r['baseline']-r['alternative'])*(1 if r['first'] else -1)
        if (len(r['features'])!=len(FEATURES[kind]) or not np.isfinite(r['features']).all()
                or not np.isfinite(expected) or expected!=r['delta']):
            raise ValueError('Invalid label')
    if counts!={(s,b,k,t):n for s in seeds for b,k in CELLS for t,n in SAMPLES_PER_PATH.items()}:
        raise ValueError('Missing labeled decisions')


def model_record(rows,kind):
    records = [r for r in rows if r['kind']==kind]
    x = np.asarray([r['features'] for r in records])
    y = np.asarray([r['delta'] for r in records])
    if kind=='PR':
        x = np.vstack([x,-x])
        y = np.r_[y,-y]
    center,scale = x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-12]=1.
    model = fit(records,kind,PENALTY)
    # Independent augmented least squares check of standardized ridge.
    z = (x-center)/scale
    augmented = np.vstack([z,np.eye(z.shape[1])*np.sqrt(len(x)*PENALTY)])
    beta = np.linalg.lstsq(augmented,np.r_[y-y.mean(),np.zeros(z.shape[1])],rcond=None)[0]
    if not np.allclose(beta/scale,model.weights,rtol=1e-7,atol=1e-12):
        raise ArithmeticError('Coefficient audit failed')
    fitted = np.array([model.predict(r['features']) for r in records])
    cutoffs = np.quantile(abs(fitted),QUANTILES)
    if not np.allclose(fitted, np.einsum('ij,j->i',z[:len(records)],beta)+y.mean(),atol=1e-12):
        raise ArithmeticError('Normalization mismatch')
    return dict(model=asdict(model),center=center.tolist(),scale=scale.tolist(),
                standardized_slopes=beta.tolist(),standardized_intercept=float(y.mean()),
                cutoffs=cutoffs.tolist(),n=len(records),features=FEATURES[kind])


def train(root,workers):
    root = Path(root)
    cfg = plan()
    root.mkdir(parents=True,exist_ok=False)
    write(root/'plan.json',cfg)
    w = LinearWeights(**cfg['weights'])
    seeds = block(cfg,'training')
    rows = []
    with (root/'labels.jsonl').open('w') as file:
        for vals in batch(examples,[(s,w) for s in seeds],workers):
            for row in vals:
                file.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            rows.extend(vals)
    verify_labels(rows,seeds)
    artifact = {k:model_record(rows,k) for k in FEATURES}
    artifact['files'] = {name:digest(root/name) for name in ('plan.json','labels.jsonl')}
    write(root/'trained.json',artifact)
    return artifact


def locked(root,file):
    item = json.loads((root/file).read_text())
    if any(digest(root/k)!=v for k,v in item['files'].items()):
        raise ValueError('Changed inputs for '+file)
    return item

def enabled(item,index):
    return replace(Policy(**item['model']),threshold=item['cutoffs'][index])


def selection_one(job):
    seed,w,trained = job
    rows,counts = [],[]
    for b,k in CELLS:
        h = route(seed,b,k,'C',w)
        ids = join(h,k,'C',w)
        base = score(h,k,ids)
        for i,q in enumerate(QUANTILES):
            meta = dict(seed=seed,platform=b,target=k,index=i,quantile=q,baseline=base)
            by = {}
            pr = predict_route(enabled(trained['PR'],i),by)
            path = route(seed,b,k,'C',w,decide=pr)
            picked = join(path,k,'C',w)
            total = sum(p[0] for p in by.values())
            changes = sum(p[1] for p in by.values())
            for (stage,d),(n,c) in by.items():
                counts.append(dict(**meta,stage=stage,direction=d,opportunities=n,changes=c))
            rows.append(dict(**meta,kind='PR',sw=score(path,k,picked),
                             opportunities=total,changes=changes))
            counter = [0,0]
            pj = predict_join(enabled(trained['PJ'],i))
            def observe(key,obs,default):
                decision = pj(key,obs,default)
                counter[0]+=1
                counter[1]+=int(decision!=default)
                return decision
            picked = join(h,k,'C',w,decide=observe)
            rows.append(dict(**meta,kind='PJ',sw=score(h,k,picked),
                             opportunities=counter[0],changes=counter[1]))
    return rows,counts


def select_cutoffs(df,counters,seeds):
    complete(df,dict(seed=seeds,platform=PLATFORMS,target=KEYS,kind=list(FEATURES),
                     index=range(len(QUANTILES))))
    df = df.copy()
    df['gain'] = df.baseline-df.sw
    summary = df.groupby(['kind','index','quantile'],as_index=False).agg(
        sw=('sw','mean'),baseline=('baseline','mean'),gain=('gain','mean'),
        changes=('changes','sum'),opportunities=('opportunities','sum'))
    summary['rate'] = summary.changes/summary.opportunities
    eligible = summary[summary.changes>0].sort_values(['sw','index'])
    choices = eligible.drop_duplicates('kind').set_index('kind')['index'].to_dict()
    if set(choices)!=set(FEATURES):
        raise ValueError('No active threshold on selection seeds')
    compare = counters.groupby(['seed','platform','target','index'])[['changes','opportunities']].sum()
    actual = df[df.kind=='PR'].set_index(['seed','platform','target','index'])
    if not compare.sort_index().equals(actual[compare.columns].sort_index()):
        raise ValueError('PR exposure counts do not match')
    data = counters[counters['index']==choices['PR']]
    rates = data.groupby(['platform','stage','direction'],as_index=False)[['changes','opportunities']].sum()
    complete(rates,dict(platform=PLATFORMS,stage=[0,1,2],direction=[-1,1]))
    rates['rate'] = rates.changes/rates.opportunities
    return summary,choices,rates


def select(root,workers):
    root = Path(root)
    cfg = json.loads((root/'plan.json').read_text())
    if cfg!=plan():
        raise ValueError('Changed protocol')
    w = LinearWeights(**cfg['weights'])
    train_fit = locked(root,'trained.json')
    seeds = block(cfg,'selection')
    rows,counts = [],[]
    for v,a in batch(selection_one,[(s,w,train_fit) for s in seeds],workers):
        rows.extend(v)
        counts.extend(a)
    save(root,'selection',pd.DataFrame(rows))
    save(root,'selection_counts',pd.DataFrame(counts))
    summary,choices,rates = select_cutoffs(read(root,'selection'),read(root,'selection_counts'),seeds)
    save(root,'thresholds',summary)
    save(root,'rates',rates)
    models = {k:asdict(enabled(train_fit[k],i)) for k,i in choices.items()}
    files = ['plan.json','trained.json','selection.csv','selection_counts.csv','rates.csv','thresholds.csv']
    selected = dict(models=models,indices=choices,quantiles={k:QUANTILES[i] for k,i in choices.items()},
                    rates=rates.to_dict('records'),files={f:digest(root/f) for f in files})
    write(root/'models.json',selected)
    return selected
