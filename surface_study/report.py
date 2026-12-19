"""Paired seed inference, paired variability summaries and spatial contrasts."""
from itertools import combinations
import numpy as np
import pandas as pd
from .analysis import estimate, holm
from .protocol import COMPLEXITY, PRIMARY, VALIDATION, SELECTION
from .study import (KEYS, DESIGNS, PLATFORMS, MEASURES, OPPOSITE, NEIGHBORS,
                    read, save, curves)
from .material import CORE

INDEX = ['seed','platform','target']


def effect_rows(df, definitions):
    """All coefficients are in benefit orientation. Preserve within-seed pairing."""
    rows = []
    for metric in ('sw','fine'):
        v = df.pivot(index=INDEX,columns='condition',values=metric)
        if not np.isfinite(v.to_numpy()).all():
            raise ValueError('Missing paired outcome')
        for b in ('pooled',*PLATFORMS):
            data = v if b=='pooled' else v.xs(b,level='platform')
            av = data.groupby('seed').mean()
            results = []
            for label,terms in definitions.items():
                value = sum(av[x]*c for x,c in terms.items())
                results.append(dict(metric=metric,platform=b,contrast=label,**estimate(value)))
            for r,p in zip(results,holm([r['p'] for r in results])):
                r['p_holm'] = p
                rows.append(r)
    return pd.DataFrame(rows)


def spatial(df,definitions):
    """Reuse this function for registered prediction contrasts after the formal test."""
    rows = []
    for metric in ('sw','fine'):
        v = df.pivot(index=INDEX,columns='condition',values=metric)
        for name,terms in definitions.items():
            a = sum(v[x]*c for x,c in terms.items())
            pat = a.groupby(['seed','target']).mean().unstack()
            u,s,t = [(pat[x]+pat[y])/2 for x,y in zip(KEYS[:3],KEYS[3:])]
            platform = a.groupby(['seed','platform']).mean().unstack()
            out = {'uniform':u,'single':s,'two':t,'helices-uniform':(s+t)/2-u,'two-single':t-s,
                   'mobile-fixed':platform.mobile-platform.fixed,
                   'large-small':pat[KEYS[3:]].mean(1)-pat[KEYS[:3]].mean(1)}
            for factor,d in out.items():
                rows.append(dict(metric=metric,contrast=name,factor=factor,**estimate(d)))
    return pd.DataFrame(rows)


def validation_summary(df):
    rows = []
    for cond,x in df.groupby('condition'):
        for platform in ('pooled',*PLATFORMS):
            v = x if platform=='pooled' else x[x.platform==platform]
            y = v.groupby('seed')[MEASURES+['fine','radius_swap','pattern_swap']].mean()
            row = dict(condition=cond,platform=platform,n=len(y),**y.mean().to_dict())
            for col in ['sw','radius_swap','pattern_swap','resultant','kuiper']:
                st = estimate(y[col])
                for prefix in ('lo','hi'):
                    row[col+'_'+prefix] = st[prefix]
            rows.append(row)
    return pd.DataFrame(rows)


def swaps(df,label):
    rows = []
    for (b,c),x in df.groupby(['platform','condition']):
        v = {k:x[x.target==k].set_index('seed').sort_index() for k in KEYS}
        for left,right in combinations(KEYS,2):
            if right not in (OPPOSITE[left],*NEIGHBORS[left]):
                continue
            a,d = v[left],v[right]
            pair = (a['cost_'+right]-a.sw+d['cost_'+left]-d.sw)/2
            rows.append(dict(platform=b,condition=c,metric=label,left=left,right=right,
                             factor='radius' if right==OPPOSITE[left] else 'pattern',**estimate(pair)))
    return pd.DataFrame(rows)


def stability(data):
    """Bootstrap complete seeds, never pool observations from unlike tasks for an SD."""
    table = data[data.condition.isin(CORE)].pivot(index='seed',
                columns=['platform','target','condition'],values='sw')
    idx = pd.MultiIndex.from_product([PLATFORMS,KEYS,CORE])
    x = table[idx].to_numpy().reshape(len(table),2,6,len(CORE))
    if not np.isfinite(x).all():
        raise ValueError('Incomplete stability panel')
    # Multinomial counts correspond to resampling entire paired seed vectors.
    n = len(x)
    rng = np.random.Generator(np.random.PCG64(SELECTION['bootstrap_seed']))
    counts = rng.multinomial(n,np.full(n,1/n),size=SELECTION['bootstrap_reps'])
    first = np.einsum('ij,jklm->iklm',counts,x)
    second = np.einsum('ij,jklm->iklm',counts,x*x)
    boot = np.sqrt(np.maximum(0,second-first*first/n)/(n-1))
    obs = x.std(0,ddof=1)
    rows = []
    comparisons = {'self':('A3','B3'),'peer':('B3','C3'),'total':('A3','C3'),
                   'join_none':('C1','C3'),'join_random':('C2','C3')}
    for b,mask in [('pooled',slice(None)),('fixed',slice(0,1)),('mobile',slice(1,2))]:
        for name,(a,c) in comparisons.items():
            i,j = CORE.index(a),CORE.index(c)
            delta = (boot[:,mask,:,i]-boot[:,mask,:,j]).mean((1,2))
            point = obs[mask].mean((0,1))
            lo,hi = np.quantile(delta,[.025,.975])
            rows.append(dict(platform=b,contrast=name,baseline=a,condition=c,n=n,
                             before=point[i],after=point[j],sd_reduction=point[i]-point[j],
                             lo=lo,hi=hi))
    return pd.DataFrame(rows)


def deployment_summaries(root):
    v = read(root,'validation')
    fine = read(root,'fine_replay')
    summary = validation_summary(v)
    save(root,'deployment',summary)
    save(root,'deployment_effects',effect_rows(v,VALIDATION))
    save(root,'swaps',pd.concat([swaps(v,'sw'),swaps(fine,'fine')]))
    fine_overall = fine.groupby(['seed','platform'])[['radius_swap','pattern_swap']].mean()
    save(root,'fine_response',pd.DataFrame([dict(platform=b,factor=c,**estimate(x[c]))
        for b,x in fine_overall.groupby(level='platform') for c in fine_overall]))


def summaries(root):
    deployment_summaries(root)
    material_summaries(root)


def material_summaries(root,mechanisms=None):
    m = read(root,'material')
    cells = curves(m)
    save(root,'cells',cells)
    by = cells.groupby(['platform','condition'])[MEASURES+['sd','q90']].mean().reset_index()
    pooled = cells.groupby('condition')[MEASURES+['sd','q90']].mean().reset_index()
    pooled['platform'] = 'pooled'
    save(root,'performance',pd.concat([by,pooled]))
    save(root,'stability',stability(m))
    save(root,'effects',effect_rows(m,PRIMARY))
    extras = {'self_none':{'A1':1,'B1':-1},'self_random':{'A2':1,'B2':-1},
              'total':{'A3':1,'C3':-1},'join_target':{'C3TK':1,'C3':-1},
              'peer_rr_only':{'B3':1,'C3S':-1},'peer_rj_only':{'B3':1,'B3F':-1},
              'peer_none':{'B1':1,'C1':-1},'peer_random':{'B2':1,'C2':-1}}
    save(root,'auxiliary',effect_rows(m,extras))
    if mechanisms is None:
        mechanisms = {k:PRIMARY[k] for k in COMPLEXITY if k in PRIMARY}
    save(root,'complexity',spatial(m,mechanisms))
    sweep = read(root,'sweep')
    keys = ['platform','arm','percent']
    sweep = sweep.groupby(keys+['target'],as_index=False).agg(
            sw=('sw','mean'),sd=('sw','std'),joints=('joints','mean'),resultant=('resultant','mean'))
    save(root,'probability',sweep.groupby(keys,as_index=False)[['sw','sd','joints','resultant']].mean())
    profiles = read(root,'profiles')
    save(root,'radial',profiles.groupby(['platform','target','condition','h'],as_index=False)[
         ['m','spread','expected_m','expected_spread']].mean())
