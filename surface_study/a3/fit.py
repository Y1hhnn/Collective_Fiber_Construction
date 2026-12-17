"""Fit shared standardized ridge models. Threshold selection uses only the selection split."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .local import Policy
from .sampling import config, seeds, FEATURES
from .trials import PLATFORMS, TARGETS, N_PJ
from .rollout import grid


def load_data(dest,split):
    ids = seeds(split)
    d = pd.read_csv(Path(dest)/(split+'.csv'))
    if (set(d.seed)!=set(ids) or d.isna().any().any()
            or set(d.platform)!=set(PLATFORMS) or set(d.target)!=set(TARGETS)
            or set(d.kind)!={'PR','PJ'} or not d['first'].isin([0,1]).all()
            or d.duplicated(['seed','platform','target','kind','address']).any()
            or not np.isfinite(d[FEATURES+['delta','other','baseline']]).all().all()
            or not np.allclose(d.delta,(2*d['first']-1)*(d.baseline-d.other),atol=1e-9,rtol=0)):
        raise ValueError('Inconsistent A3 sample or partition')
    groups = d.groupby(['seed','platform','target'])
    counts = groups.kind.value_counts().unstack(fill_value=0)
    if (len(counts)!=len(ids)*6 or not (counts.PR==1).all() or not (counts.PJ==N_PJ).all()
            or groups.baseline.nunique().max()!=1 or (d.eligible<=0).any() or (d.crossings<N_PJ).any()):
        raise ValueError('Incomplete decision grid or inconsistent reference')
    return d


def ridge(x,y,penalty):
    center,scale = x.mean(0),x.std(0)
    scale[scale<1e-12] = 1.
    z = (x-center)/scale
    # Compute the small Gram matrix directly. Check the solution independently in audit.
    gram = np.einsum('ni,nj->ij',z,z)/len(x)
    rhs = np.einsum('ni,n->i',z,y-y.mean())/len(x)
    slopes = np.linalg.solve(gram+penalty*np.eye(x.shape[1]),rhs)
    if not np.isfinite(slopes).all():
        raise FloatingPointError('Invalid ridge coefficients')
    weights = slopes/scale
    return Policy(tuple(weights.tolist()),float(y.mean()-np.dot(center,weights)),0.)


def predict(policy,frame):
    return np.einsum("ij,j->i",frame[FEATURES].to_numpy(float),policy.weights)+policy.intercept


def frozen(dest):
    bundle = json.loads((Path(dest)/'models.json').read_text())
    if bundle['protocol']!=config():
        raise ValueError('Models do not match the A3 protocol')
    result = {k:Policy(**bundle[k]['policy']) for k in ('PR','PJ')}
    for m in result.values():
        if (len(m.weights)!=len(FEATURES) or m.threshold<0
                or not np.isfinite([*m.weights,m.intercept,m.threshold]).all()):
            raise ValueError('Invalid model parameters')
    return result


def fit(dest,workers):
    dest = Path(dest)
    cfg = config()
    training = load_data(dest,'train')
    select = load_data(dest,'select')
    policies,thresholds,penalties = {},{},{}
    losses = []
    for kind in ('PR','PJ'):
        t = training[training.kind==kind]
        hold = select[select.kind==kind]
        x,y = t[FEATURES].to_numpy(float),t.delta.to_numpy()
        candidates = []
        for alpha in cfg['ridge_penalties']:
            model = ridge(x,y,alpha)
            resid = predict(model,hold)-hold.delta
            loss = float(np.mean(resid**2))
            losses.append(dict(kind=kind,penalty=alpha,selection_mse=loss))
            candidates.append((loss,alpha,model))
        _,penalties[kind],policies[kind] = min(candidates,key=lambda v:v[:2])
        fitted = abs(predict(policies[kind],t))
        thresholds[kind] = [float(np.quantile(fitted,q)) if q else 0.
                            for q in cfg['threshold_quantiles']]
    pd.DataFrame(losses).to_csv(dest/'ridge.csv',index=False)
    args = [(s,p,cfg['gain'],policies,thresholds) for s in seeds('select') for p in PLATFORMS]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(grid,args,chunksize=2) for r in group]
    table = pd.DataFrame(rows)
    table.to_csv(dest/'tuning_raw.csv',index=False)
    selection = table.groupby(['kind','index','threshold'],as_index=False)[
        ['baseline','tv','delta','eligible','changed']].mean()
    selection['quantile'] = selection['index'].map(dict(enumerate(cfg['threshold_quantiles'])))
    selection.to_csv(dest/'thresholds.csv',index=False,float_format='%.10g')
    result = dict(protocol=cfg)
    for kind,model in policies.items():
        best = selection[selection.kind==kind].sort_values(['tv','index'],ascending=[True,False]).iloc[0]
        result[kind] = dict(penalty=penalties[kind],quantile=float(best['quantile']),
                            policy=dict(asdict(model),threshold=float(best.threshold)))
    (dest/'models.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return frozen(dest)
