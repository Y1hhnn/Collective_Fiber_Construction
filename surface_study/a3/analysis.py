"""Seed-paired diagnostics and closed-loop evaluation on untouched A3 validation seeds."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..a1.validate import interval
from .sampling import config,seeds,FEATURES
from .fit import predict,load_data,frozen
from .rollout import closed
from .trials import batch,PLATFORMS,TARGETS

METRICS = ['tv','swap',*TARGETS]
CONDITIONS = ['C','D','E','F','NoJoin','Random30']
KEY = ['seed','platform','condition']


def diagnose(d,policies):
    records = []
    for kind,policy in policies.items():
        x = d[d.kind==kind].copy()
        y = predict(policy,x)
        truth = x.delta.to_numpy()
        significant = abs(truth)>config()['directional_cutoff_pp'][kind]
        first = x['first'].to_numpy().astype(bool)
        decision = np.where(abs(y)<=policy.threshold,first,y<0)
        change = decision!=first
        x['mae'] = abs(y-truth)
        x['zero_mae'] = abs(truth)
        x['informative_pct'] = 100.*significant
        x['correct_pct'] = np.where(significant,100.*((y<0)==(truth<0)),np.nan)
        x['active_pct'] = 100.*(abs(y)>policy.threshold)
        x['changed_pct'] = 100.*change
        x['one_step'] = np.where(change,x.other-x.baseline,0.)
        x['oracle_step'] = np.minimum(0.,x.other-x.baseline)
        for platform,group in x.groupby('platform'):
            # A seed contributes at most one average per diagnostic, including ties.
            for name in ['mae','zero_mae','informative_pct','correct_pct','active_pct',
                         'changed_pct','one_step','oracle_step','eligible','crossings']:
                v = group.groupby('seed')[name].mean().dropna()
                records.append(dict(kind=kind,platform=platform,metric=name,**interval(v)))
    return pd.DataFrame(records)


def summary(scores,diag):
    """RandomK replicates are averaged after scoring each full target pair."""
    df = scores.copy()
    df.loc[df.condition.str.startswith('RandomK'),'condition']='RandomK'
    df = df.groupby(KEY,as_index=False)[METRICS].mean()
    means = df.groupby(['platform','condition'])[METRICS].mean().reset_index()
    records = []
    for m in METRICS:
        w = df.pivot(index='seed',columns=['platform','condition'],values=m)
        diffs = {}
        for p in PLATFORMS:
            v = w[p]
            diffs[p] = {name+'-C':v[name]-v.C for name in ('D','E','F','NoJoin','Random30')}
            diffs[p]['E-RandomK'] = v.E-v.RandomK
            diffs[p]['E-NoJoin'] = v.E-v.NoJoin
            diffs[p]['E-Random30'] = v.E-v.Random30
            diffs[p]['PR_x_PJ'] = (v.F-v.E)-(v.D-v.C)
            for k,values in diffs[p].items():
                records.append(dict(platform=p,metric=m,contrast=k,**interval(values)))
        for k,v in diffs['mobile'].items():
            records.append(dict(platform='mobile_minus_fixed',metric=m,contrast=k,
                                **interval(v-diffs['fixed'][k])))
    actions = diag[diag.condition.isin(CONDITIONS)].groupby(['platform','condition'])[
        ['crossings','clips','pr_eligible','pr_changed','pj_changed']].mean().reset_index()
    return means,pd.DataFrame(records),actions


def apply(dest,workers):
    dest = Path(dest)
    cfg = config()
    policies = frozen(dest)
    args = [(s,p,cfg['gain'],policies,cfg['random_k_draws']) for s in seeds('validate') for p in PLATFORMS]
    scores,diag = [],[]
    with ProcessPoolExecutor(workers) as pool:
        for rows,actions in pool.map(closed,args,chunksize=2):
            scores.extend(rows)
            diag.extend(actions)
    pd.DataFrame(scores).to_csv(dest/'closed.csv',index=False)
    pd.DataFrame(diag).to_csv(dest/'actions.csv',index=False)


def verify_fit(dest,training,models):
    """Cross-check selected regularization, thresholds and full-precision weights by SVD."""
    bundle = json.loads((dest/'models.json').read_text())
    ridge = pd.read_csv(dest/'ridge.csv')
    grid = pd.read_csv(dest/'thresholds.csv')
    for kind,model in models.items():
        losses = ridge[ridge.kind==kind].sort_values(['selection_mse','penalty'])
        best = grid[grid.kind==kind].sort_values(['tv','index'],ascending=[True,False]).iloc[0]
        alpha = bundle[kind]['penalty']
        if (losses.iloc[0].penalty!=alpha or best['quantile']!=bundle[kind]['quantile']
                or not np.isclose(model.threshold,best.threshold,rtol=1e-8,atol=1e-10)):
            raise ValueError('Selected parameters disagree with development summaries')
        t = training[training.kind==kind]
        x = t[FEATURES].to_numpy(float)
        y = t.delta.to_numpy()
        scale = x.std(0)
        scale[scale<1e-12] = 1.
        u,s,v = np.linalg.svd((x-x.mean(0))/scale,full_matrices=False)
        slopes = np.dot(v.T,s/(s*s+len(y)*alpha)*np.dot(u.T,y-y.mean()))/scale
        np.testing.assert_allclose(slopes,model.weights,atol=1e-8,rtol=0)
        np.testing.assert_allclose(y.mean()-np.dot(x.mean(0),slopes),model.intercept,atol=1e-8,rtol=0)
        q = best['quantile']
        expected = np.quantile(abs(predict(model,t)),q) if q else 0.
        np.testing.assert_allclose(expected,model.threshold,atol=1e-10,rtol=0)


def check(dest):
    dest = Path(dest)
    cfg = config()
    models = frozen(dest)
    if json.loads((dest/'protocol.json').read_text())!=cfg:
        raise ValueError('A3 protocol changed')
    counts = {}
    for split in ('train','select','validate'):
        d = load_data(dest,split)
        if split=='train':
            verify_fit(dest,d,models)
        counts[split] = {k:int(n) for k,n in d.kind.value_counts().items()}
        # Regenerate two full seeds, comparing features, addresses and both outcomes.
        for seed in (seeds(split).start,seeds(split).stop-1):
            actual = d[d.seed==seed].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual,pd.DataFrame(batch((seed,cfg['gain']))),
                                          check_dtype=False,atol=1e-9,rtol=0)
    # Only the final loop's validation frame enters the diagnostic estimates.
    diag = pd.read_csv(dest/'actions.csv')
    scores = pd.read_csv(dest/'closed.csv')
    ks = ['RandomK'+str(i) for i in range(cfg['random_k_draws'])]
    index = pd.MultiIndex.from_product([seeds('validate'),PLATFORMS,CONDITIONS+ks],names=KEY)
    if (not scores.set_index(KEY).index.sort_values().equals(index.sort_values())
            or not diag.set_index(KEY+['target']).index.sort_values().equals(
                pd.MultiIndex.from_product([seeds('validate'),PLATFORMS,CONDITIONS+ks,TARGETS],
                                           names=KEY+['target']).sort_values())
            or not np.isfinite(scores[METRICS]).all().all()
            or not np.allclose(scores.tv,scores[list(TARGETS)].mean(axis=1),atol=1e-9,rtol=0)
            or (scores.swap.abs()>10+1e-9).any()):
        raise ValueError('Invalid A3 validation grid or score')
    w = diag.pivot(index=['seed','platform','target'],columns='condition',values='clips')
    cross = diag.pivot(index=['seed','platform','target'],columns='condition',values='crossings')
    if (any(not w[k].equals(w.E) for k in ks) or (w.NoJoin!=0).any()
            or (w>cross).any().any() or (w<0).any().any()
            or any(not cross[k].equals(cross.C) for k in ks+['E','Random30','NoJoin'])
            or not cross.D.equals(cross.F)):
        raise ValueError('Inconsistent paired path or clip control')
    ref = d[d.kind=='PR'].pivot(index=['seed','platform'],columns='target',values='baseline')
    c = scores[scores.condition=='C'].set_index(['seed','platform']).sort_index()
    np.testing.assert_allclose(ref[list(TARGETS)],c[list(TARGETS)],atol=1e-9,rtol=0)
    for seed in (seeds('validate').start,seeds('validate').stop-1):
        for p in PLATFORMS:
            trial = closed((seed,p,cfg['gain'],models,cfg['random_k_draws']))
            for t,rows in zip((scores,diag),trial):
                group = t[(t.seed==seed)&(t.platform==p)].reset_index(drop=True)
                pd.testing.assert_frame_equal(group,pd.DataFrame(rows),check_dtype=False,atol=1e-9,rtol=0)
    means,contrasts,actions = summary(scores,diag)
    for name,tab in [('means',means),('contrasts',contrasts),('diagnostics',diagnose(d,models)),
                     ('action_means',actions)]:
        tab.to_csv(dest/(name+'.csv'),index=False,float_format='%.9f')
    audit = dict(partitions=counts,validation_seeds=len(seeds('validate')),
                 validation_platform_target_blocks=len(w),validation_conditions=CONDITIONS+ks,
                 svd_verified=True,rechecked_label_seeds=6,rechecked_closed_seeds=2,
                 model_sha256=hashlib.sha256((dest/'models.json').read_bytes()).hexdigest())
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit
