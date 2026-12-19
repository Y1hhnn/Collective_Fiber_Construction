"""Report the registered families on whole paired seeds and separate diagnostics."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import holm, estimate
from .protocol import PRIMARY, PREDICT, COMPLEXITY, MODERATORS
from .study import MEASURES, KEYS, PLATFORMS, read, save, curves
from .report import INDEX, effect_rows, spatial, stability
from .formal import SCHEMA
from .studies import MECHANISMS as SPATIAL, probability_tables

ARCHIVED_SPATIAL = {k:{**PRIMARY,**PREDICT}[k] for k in COMPLEXITY}
PATTERN_CONTRASTS = ('helices-uniform','two-single')
AUX = {
    'total':{'A3':1,'C3':-1},'self_none':{'A1':1,'B1':-1},'self_random':{'A2':1,'B2':-1},
    'peer_none':{'B1':1,'C1':-1},'peer_random':{'B2':1,'C2':-1},
    'peer_rr_only':{'B3':1,'C3S':-1},'peer_rj_only':{'B3':1,'B3F':-1},
    'join_target':{'C3TK':1,'C3':-1},'PJ_target':{'TargetK':1,'PJ':-1},
    'increment_PJ':{'PR':1,'PR+PJ':-1},'increment_PR':{'PJ':1,'PR+PJ':-1},
    'combined_count':{'CombinedK':1,'PR+PJ':-1},
    'combined_target':{'CombinedTK':1,'PR+PJ':-1}}


def spatial_family(df, moderators=MODERATORS, mechanisms=SPATIAL):
    out = spatial(df,mechanisms)
    out['p_holm'] = np.nan
    for metric in ('sw','fine'):
        group = (out.metric==metric)&out.factor.isin(moderators)
        if group.sum()!=len(mechanisms)*len(moderators):
            raise ValueError('Incomplete spatial family')
        out.loc[group,'p_holm'] = holm(out.loc[group,'p'])
    return out


def cross_study(df, spatial_results, moderators=MODERATORS, mechanisms=SPATIAL):
    """Disaggregate benefits within each paired seed. B and C share one family of tests."""
    rows = []
    spatial_index = spatial_results.set_index(['metric','contrast','factor'])
    for metric in ('sw','fine'):
        scores = df.pivot(index=INDEX, columns='condition', values=metric)
        for name, terms in mechanisms.items():
            gain = sum(scores[arm]*weight for arm, weight in terms.items())
            values = gain.unstack(['platform','target'])
            expected = pd.MultiIndex.from_product([PLATFORMS, KEYS])
            if (not values.columns.sort_values().equals(expected.sort_values())
                    or not np.isfinite(values.to_numpy()).all()):
                raise ValueError('Incomplete cross-study panel')

            def add(section, role, platform, factor, series):
                stats = estimate(series)
                # Keep exploratory and secondary estimates separate from the registered tests.
                stats['p'] = stats['p_holm'] = np.nan
                if role == 'primary':
                    registered = spatial_index.loc[(metric, name, factor)]
                    if not np.isclose(registered['mean'], stats['mean'], atol=1e-12, rtol=0):
                        raise ValueError('Spatial contrast mismatch')
                    stats['p'], stats['p_holm'] = registered.p, registered.p_holm
                rows.append(dict(metric=metric, section=section, role=role, contrast=name,
                                 platform=platform, factor=factor, **stats))

            fixed, mobile = values['fixed'], values['mobile']
            for platform, panel in [('fixed',fixed), ('mobile',mobile),
                                    ('mobile-fixed',mobile-fixed)]:
                add('A','secondary',platform,'all',panel.mean(axis=1))

            # T1–T3 and T4–T6 repeat the same three patterns at the two radii.
            for platform, panel in [('pooled',(mobile+fixed)/2), ('fixed',fixed),
                                    ('mobile',mobile), ('mobile-fixed',mobile-fixed)]:
                u, one, two = [(panel[a]+panel[b])/2 for a,b in zip(KEYS[:3],KEYS[3:])]
                small = panel[KEYS[:3]].mean(axis=1)
                large = panel[KEYS[3:]].mean(axis=1)
                patterns = {'uniform':u, 'single':one, 'two':two,
                            'helices-uniform':(one+two)/2-u, 'two-single':two-one}
                radii = {'small':small, 'large':large, 'large-small':large-small}
                if platform == 'pooled':
                    for key, vec in patterns.items():
                        role = 'primary' if key in moderators else 'descriptive'
                        add('B',role,platform,key,vec)
                    for key, vec in radii.items():
                        role = 'primary' if key in moderators else 'secondary'
                        add('C',role,platform,key,vec)
                else:
                    for key, vec in {**patterns, **radii}.items():
                        if platform != 'mobile-fixed' or key in (*PATTERN_CONTRASTS,'large-small'):
                            add('D','exploratory',platform,key,vec)
    return pd.DataFrame(rows).sort_values('section',kind='stable').reset_index(drop=True)


def paired_estimates(df, moderators=MODERATORS, mechanisms=SPATIAL):
    results = {}
    for name,terms in [('history',PRIMARY),('prediction',PREDICT),('auxiliary',AUX)]:
        stats = effect_rows(df,terms)
        # Only the two prespecified pooled families receive adjusted p-values.
        stats.loc[(stats.platform!='pooled') | (name=='auxiliary'),'p_holm'] = np.nan
        results[name] = stats
    results['complexity'] = spatial_family(df,moderators,mechanisms)
    results['cross_study'] = cross_study(df,results['complexity'],moderators,mechanisms)
    results['stability'] = stability(df)
    return results


def paired_core(df):
    """Compact, auditable scores. Primary contrasts need no raw paths."""
    return df[[*INDEX,'condition','sw','fine']].sort_values([*INDEX,'condition']).reset_index(drop=True)


def summarize_diagnostics(labels):
    # The label counts per seed and platform are fixed by the design.
    groups = []
    for platform in ['pooled',*PLATFORMS]:
        loc = labels if platform=='pooled' else labels[labels.platform==platform]
        for kind,d in loc.groupby('kind'):
            s = d.groupby('seed')[SCHEMA].sum()
            v = s.sum()
            def ratio(x,y):
                return float(v[x]/v[y]) if v[y] else np.nan
            out = dict(platform=platform,kind=kind,n=len(s),labels=int(v.total),
                       mae=ratio('abs_error','total'),rmse=np.sqrt(ratio('squared_error','total')),
                       zero_mae=ratio('null_mae','total'),sign=ratio('correct','nonzero'),
                       coverage=ratio('covered','total'),covered_sign=ratio('covered_correct','covered_nonzero'),
                       changed=ratio('changed','total'),change_accuracy=ratio('successful_changes','changed'),
                       changes=int(v.changed),gain_per_change=ratio('realized_gain','changed'),
                       nonzero=int(v.nonzero))
            benefit = estimate(s.realized_gain/s.total)
            out.update(gain_per_sample=benefit['mean'],lo=benefit['lo'],hi=benefit['hi'])
            groups.append(out)
    return pd.DataFrame(groups)


def action_summary(events):
    result = []
    counts = ['rr_n','rr_changed','rr_covered','rj_n','rj_changed','rj_covered','joints']
    for platform in ['pooled',*PLATFORMS]:
        data = events if platform=='pooled' else events[events.platform==platform]
        for name,g in data.groupby('condition'):
            n = g[counts].sum()
            out = dict(platform=platform,condition=name,n=g.seed.nunique(),builds=len(g),
                       **{k:int(n[k]) for k in counts})
            for prefix in ('rr','rj'):
                out[prefix+'_rate'] = n[prefix+'_changed']/n[prefix+'_n']
                out[prefix+'_exposure'] = n[prefix+'_covered']/n[prefix+'_n']
                out[prefix+'_per_build'] = n[prefix+'_changed']/len(g)
            result.append(out)
    return pd.DataFrame(result)


def per_target_gains(df):
    v = df.pivot(index=INDEX,columns='condition',values='sw')
    rows = []
    for (b,k),g in v.groupby(['platform','target']):
        for name,formula in SPATIAL.items():
            x = sum(g[arm]*coef for arm,coef in formula.items())
            rows.append(dict(platform=b,target=k,contrast=name,**estimate(x)))
    return pd.DataFrame(rows)


def summarize(root):
    root = Path(root)
    data = pd.concat([read(root,'material'),read(root,'predictive')],ignore_index=True)
    scores = paired_core(data)
    with (root/'scores.csv.gz').open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as out:
            scores.to_csv(out,index=False,float_format='%.12g')
    save(root,'target_gains',per_target_gains(scores))
    for name,frame in paired_estimates(scores).items():
        save(root,name,frame)
    cells = curves(data)
    save(root,'cells',cells)
    by = cells.groupby(['platform','condition'])[MEASURES+['sd','q90']].mean().reset_index()
    pooled = cells.groupby('condition')[MEASURES+['sd','q90']].mean().reset_index()
    pooled['platform'] = 'pooled'
    save(root,'performance',pd.concat([by,pooled]))
    save(root,'quality',summarize_diagnostics(read(root,'diagnostics')))
    # The IA comparison uses the identical main-panel C3 releases.
    from .nine_analysis import radial_rows
    radial,spacing = radial_rows(data[data.condition.isin(['A3','B3','C3'])])
    save(root,'radial_summary',radial)
    save(root,'spacing',spacing)
    joined = {a+i+'-'+a+j:{a+i:1,a+j:-1} for a in 'ABC' for i,j in ('12','13','23')}
    save(root,'joining',effect_rows(data,joined))
    save(root,'actions',action_summary(read(root,'interventions')))
    sweep = read(root,'sweep')
    interaction,by_radius = probability_tables(sweep,sorted(scores.seed.unique()))
    save(root,'history_probability',interaction)
    save(root,'probability_radius',by_radius)
    keys = ['platform','arm','percent']
    sweep = sweep.groupby(keys+['target'],as_index=False).agg(
            sw=('sw','mean'),sd=('sw','std'),joints=('joints','mean'),resultant=('resultant','mean'))
    save(root,'probability',sweep.groupby(keys,as_index=False)[['sw','sd','joints','resultant']].mean())
    profiles = read(root,'profiles')
    save(root,'radial',profiles.groupby(['platform','target','condition','h'],as_index=False)[
         ['m','spread','expected_m','expected_spread']].mean())
