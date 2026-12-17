"""Paired seed-level estimates and integrity checks for the A2 development run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..a1.model import TARGETS
from ..a1.validate import interval
from .simulate import (B, H, DRAWS, K, MODES, PASSES, PLATFORMS, STAGES, plan, simulate)

PATH = ['seed','platform','passes','mode']
EVENT = ['seed','platform','mode','stage']
KEY = PATH+['rule','draw']


def validate(s, e, seeds):
    if (s.isnull().any().any() or e.isnull().any().any() or s.duplicated(KEY).any()
            or e.duplicated(EVENT).any() or not s.rule.isin(['none','random','matched']).all()):
        raise ValueError('Missing, duplicate or unknown trial')
    expected = pd.MultiIndex.from_product([seeds, PLATFORMS, PASSES, MODES],names=PATH)
    events = pd.MultiIndex.from_product([seeds, PLATFORMS, MODES, STAGES],names=EVENT)
    random = s[s.rule=='random']
    nojoin = s[s.rule=='none']
    matched = s[s.rule=='matched']
    if (not random.set_index(PATH).index.sort_values().equals(expected.sort_values())
            or not e.set_index(EVENT).index.sort_values().equals(events.sort_values())
            or not nojoin.set_index(PATH).index.sort_values().equals(
                expected[expected.get_level_values('passes')==12].sort_values())):
        raise ValueError('Incomplete trial grid')
    sizes = s.groupby(PATH)[['path','crossings']].nunique()
    if ((sizes!=1).any().any() or not s.path.str.fullmatch('[0-9a-f]{64}').all()
            or (s.clips<0).any() or (s.clips>s.crossings).any() or (nojoin.clips!=0).any()
            or (s.loc[s.rule!='matched','draw']!=0).any()):
        raise ValueError('Changed replay path or invalid clip count')
    feasible = random[random.passes.isin(K) & (random.crossings>=random.passes.map(K))]
    want = feasible[PATH].merge(pd.DataFrame({'draw':range(1,DRAWS+1)}),how='cross')
    if (not matched.set_index(PATH+['draw']).index.sort_values().equals(
            want.set_index(PATH+['draw']).index.sort_values())
            or (matched.clips!=matched.passes.map(K)).any()):
        raise ValueError('Invalid or missing matched clip draws')
    values = s[list(TARGETS)].to_numpy()
    if (not np.isfinite(values).all() or values.min()<0 or values.max()>100
            or not np.allclose(values.mean(1),s.tv,atol=1e-8,rtol=0)
            or (s.swap!=0).any()):
        raise ValueError('Invalid TV or target-blind swap')
    ref = random[random.passes==12].set_index(['seed','platform','mode']).tv
    base = e.join(ref,on=['seed','platform','mode']).tv
    picked = e.disagree>0
    if (not np.allclose(e.base,base,rtol=0,atol=1e-8) or not e.switched.between(0,100).all()
            or not e.seen.between(0,e.decisions).all() or not e.eligible.between(1,e.decisions).all()
            or not e.disagree.between(0,np.minimum(e.seen,e.eligible)).all()
            or not (e.decisions==B*H*4).all() or not (e.before==-e.after).all()
            or not (e.before.abs()==picked.astype(int)).all()
            or not (e.loc[~picked,'base']==e.loc[~picked,'switched']).all()
            or not e.loc[picked,'agent'].between(0,B-1).all()
            or not e.loc[picked,'step'].between(0,H-1).all()
            or not e.loc[picked,'pass_id'].between(1,11).all()
            or not (e.loc[picked,'pass_id']//4==e.loc[picked,'stage'].map(
                {k:i for i,k in enumerate(STAGES)})).all()):
        raise ValueError('Invalid one-step intervention')


def paired(s):
    """Average random draws within seed. Restrict both members of a pair together."""
    cols = ['tv','swap',*TARGETS,'crossings','clips']
    q = s.groupby(PATH+['rule'],as_index=False)[cols].mean()
    keep = q.groupby(['seed','platform','passes','rule'])['mode'].transform('size')==2
    q = q[keep]
    means = q.groupby(['platform','passes','rule','mode'])[cols].mean()
    means.insert(0,'n',q.groupby(['platform','passes','rule','mode']).size())
    w = q.pivot(index='seed',columns=['platform','passes','rule','mode'],values='tv')
    result = []
    effects = {}
    def record(platform, name, vector):
        v = vector.dropna()
        stats = interval(v) if len(v)>1 else dict(n=len(v),mean=v.mean(),lo=np.nan,hi=np.nan)
        result.append(dict(platform=platform,contrast=name,**stats))
    for platform in PLATFORMS:
        def effect(p,rule):
            def col(mode):
                return w.get((platform,p,rule,mode),pd.Series(np.nan,index=w.index))
            return col('M')-col('MaskOld')
        delta = {f'random_{p}':effect(p,'random') for p in PASSES}
        delta['none_12'] = effect(12,'none')
        delta['accumulation_12_minus_4'] = delta['random_12']-delta['random_4']
        delta['observation_x_joining'] = delta['random_12']-delta['none_12']
        for p in K:
            delta[f'matched_{p}'] = effect(p,'matched')
            delta[f'matched_minus_random_{p}'] = delta[f'matched_{p}']-delta[f'random_{p}']
        effects[platform] = delta
        for name,v in delta.items():
            record(platform,name,v)
    for name,v in effects['mobile'].items():
        record('mobile_minus_fixed',name,v-effects['fixed'][name])
    return means.reset_index(),pd.DataFrame(result)


def temporal(e):
    # A switched M run has the opposite orientation. Always report full minus masked.
    x = e.copy()
    x['visibility_pct'] = 100*x.seen/x.decisions
    x['change_pct'] = 100*x.disagree/x.eligible
    x['at_changed'] = ((x.switched-x.base)*np.where(x['mode']=='M',-1,1)).where(x.disagree>0)
    x['per_free'] = x.at_changed.fillna(0)*x.change_pct/100
    rows = []
    for (platform,mode,stage),g in x.groupby(['platform','mode','stage'],sort=False):
        for metric in ['visibility_pct','change_pct','at_changed','per_free']:
            v = g[metric].dropna()
            stats = interval(v) if len(v)>1 else dict(n=len(v),mean=v.mean(),lo=np.nan,hi=np.nan)
            rows.append(dict(platform=platform,mode=mode,stage=stage,metric=metric,**stats))
    return pd.DataFrame(rows)


def check(dest):
    dest = Path(dest)
    cfg = plan()
    if json.loads((dest/'protocol.json').read_text())!=cfg:
        raise ValueError('Wrong A2 protocol')
    s = pd.read_csv(dest/'scores.csv')
    e = pd.read_csv(dest/'interventions.csv')
    seeds = range(cfg['first'],cfg['last']+1)
    validate(s,e,seeds)
    # Replay endpoint seeds from scratch, including the intervention addresses and clip draws.
    for seed in (seeds.start,seeds.stop-1):
        for actual,rows,keys in zip((s,e),simulate(seed),(KEY,EVENT)):
            a = actual[actual.seed==seed].set_index(keys).sort_index()
            b = pd.DataFrame(rows).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=0,atol=1e-8)
    means,contrasts = paired(s)
    for name,df in [('means',means),('contrasts',contrasts),('temporal',temporal(e))]:
        df.to_csv(dest/(name+'.csv'),index=False,float_format='%.8f')
    support = contrasts[contrasts.contrast.isin([f'matched_{p}' for p in K])]
    count = lambda rule: int((s.rule==rule).sum())
    audit = dict(study=cfg['study'],seeds=len(seeds),baseline_paths=count('random'),
                 baseline_depositions=int(s.loc[s.rule=='random','passes'].sum()*B*H),
                 no_join_replays=count('none'),matched_replays=count('matched'),
                 excluded_matched_pairs={f'{r.platform}_{r.contrast}':len(seeds)-int(r.n)
                    for r in support.itertuples() if r.platform in PLATFORMS},
                 audited_decisions=int(e.decisions.sum()),free_decisions=int(e.eligible.sum()),
                 disagreements=int(e.disagree.sum()),single_flips=int((e.disagree>0).sum()),
                 target_blind_max_abs_swap=float(s.swap.abs().max()),
                 regenerated_seeds=[seeds.start,seeds.stop-1])
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit
