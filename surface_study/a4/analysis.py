"""Audit paired runs, rescore released fields and report the frozen test families."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..a1.model import PLATFORMS, TARGETS, targets
from ..a1.validate import interval
from ..a2.analysis import validate, paired, temporal
from ..a3.analysis import diagnose, METRICS, KEY
from ..a3.sampling import FEATURES
from ..a3.trials import N_PJ
from ..a3.rollout import closed
from .simulate import BRANCHES, DRAWS, K, TABLES, inputs, block
from .estimands import contrasts

INDEX = ['seed','platform','target']
LOG = ['crossings','clips','pr_eligible','pr_changed','pj_changed']


def grid(frame,keys,levels):
    expected = pd.MultiIndex.from_product(levels,names=keys)
    if not frame.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError('Incomplete or duplicate rows for '+str(keys))


def verify_second(scores,actions,decisions,shares,seeds):
    names = []
    for r,p,prefix in BRANCHES:
        names.extend([r,p,prefix+'NoJoin',prefix+'Random30'])
        names.extend(prefix+'RandomK'+str(n) for n in range(DRAWS))
    grid(scores,KEY,[seeds,PLATFORMS,['Base',*names]])
    grid(actions,KEY+['target'],[seeds,PLATFORMS,names,TARGETS])
    if (shares.shape!=(len(scores),3,2,4,4) or not np.isfinite(shares).all() or shares.min()<0
            or not np.allclose(shares.sum(axis=(2,3,4)),1,rtol=0,atol=1e-9)):
        raise ValueError('Missing material or non-normalized field')
    tv = 50*np.abs(shares-targets()).sum(axis=(2,3,4))
    swapped = 50*np.abs(shares[:,[1,2]]-targets()[[2,1]]).sum(axis=(2,3,4))
    swap = (swapped-tv[:,1:]).mean(axis=1)
    if (not np.allclose(scores[METRICS],np.column_stack((tv.mean(1),swap,tv)),atol=1e-9,rtol=0)
            or (abs(scores.swap)>10+1e-9).any() or (scores.loc[scores.condition=='Base','swap']!=0).any()):
        raise ValueError('Incorrect TV, swap or field order')
    if (not actions.path.str.fullmatch('[a-f0-9]{64}').all() or actions.isna().any().any()
            or not actions.clips.between(0,actions.crossings).all()
            or not actions.pr_changed.between(0,actions.pr_eligible).all()
            or not actions.pj_changed.between(0,actions.crossings).all()):
        raise ValueError('Broken replay or action counts')
    clips = actions.pivot(index=INDEX,columns='condition',values='clips')
    for r,p,prefix in BRANCHES:
        ks = [prefix+'RandomK'+str(i) for i in range(DRAWS)]
        group = actions[actions.condition.isin([r,p,prefix+'NoJoin',prefix+'Random30',*ks])]
        if (any(not clips[k].equals(clips[p]) for k in ks) or (clips[prefix+'NoJoin']!=0).any()
                or (group.groupby(INDEX)[['path','crossings','pr_eligible','pr_changed']].nunique()!=1).any().any()
                or not np.allclose(scores.loc[scores.condition==r,TARGETS[0]],
                    scores.loc[scores.condition==prefix+'Random30',TARGETS[0]],atol=1e-9,rtol=0)):
            raise ValueError('Changed path, clock, matched count or uniform control')
    d = decisions
    numeric = FEATURES+['baseline','other','delta','crossings','eligible']
    if (d.isna().any().any() or not np.isfinite(d[numeric]).all().all()
            or not d['first'].isin([0,1]).all() or set(d.kind)!={'PR','PJ'}
            or d.duplicated(INDEX+['kind','address']).any()
            or not np.allclose(d.delta,(2*d['first']-1)*(d.baseline-d.other),atol=1e-9,rtol=0)):
        raise ValueError('Invalid counterfactual sample')
    counts = d.groupby(INDEX).kind.value_counts().unstack(fill_value=0).reset_index()
    grid(counts,INDEX,[seeds,PLATFORMS,TARGETS])
    ref = scores[scores.condition=='C'].melt(id_vars=INDEX[:2],value_vars=TARGETS,
                                             var_name='target',value_name='reference')
    ref = ref.merge(actions[actions.condition=='C'][INDEX+['crossings']],on=INDEX)
    chk = d.merge(ref,on=INDEX,validate='many_to_one',suffixes=('','_c'))
    if ((counts.PR!=1).any() or (counts.PJ!=N_PJ).any() or (d.eligible<=0).any()
            or not np.allclose(chk.baseline,chk.reference,atol=1e-9,rtol=0)
            or not chk.crossings.equals(chk.crossings_c)):
        raise ValueError('Inconsistent samples or C reference')


def collapse(frame,columns):
    # Average four already scored paired draws inside each seed, never the density fields.
    normalized = frame.condition.str.replace(r'RandomK[0-9]+$','RandomK',regex=True)
    return frame.assign(condition=normalized).groupby(KEY,as_index=False)[columns].mean()


def descriptive(two):
    records = []
    for metric in METRICS:
        w = two.pivot(index='seed',columns=['platform','condition'],values=metric)
        for p in PLATFORMS:
            v = w[p]
            for name in sorted(set(v.columns)-{'C'}):
                records.append(dict(platform=p,metric=metric,contrast=name+'-C',**interval(v[name]-v.C)))
            for a,b in [('E','RandomK'),('F','PR_RandomK'),('F','E'),('F','D')]:
                records.append(dict(platform=p,metric=metric,contrast=a+'-'+b,**interval(v[a]-v[b])))
    return pd.DataFrame(records)


def replay_check(frames,shares,seed,gain,policies):
    replay = block((seed,gain,policies))
    for table,values in zip(frames,replay[:-1]):
        original = table[table.seed==seed].reset_index(drop=True)
        pd.testing.assert_frame_equal(original,pd.DataFrame(values),check_dtype=False,atol=1e-9,rtol=0)
    np.testing.assert_allclose(shares[frames[2].seed==seed],replay[-1],atol=1e-9,rtol=0)
    for p in PLATFORMS:
        # Independent A3 evaluator for the original C/D/E/F and shared controls.
        expected = pd.DataFrame(closed((seed,p,gain,policies,DRAWS))[0]).set_index(KEY).sort_index()
        actual = frames[2].set_index(KEY).loc[expected.index]
        pd.testing.assert_frame_equal(expected,actual,atol=1e-9,rtol=0)


def check(dest):
    dest = Path(dest)
    plan,seeds,gain,policies = inputs()
    if json.loads((dest/'protocol.json').read_text())!=plan:
        raise ValueError('A4 protocol changed')
    frames = [pd.read_csv(dest/(k+'.csv')) for k in TABLES]
    one,events,scores,actions,d = frames
    shares = np.load(dest/'shares.npy',allow_pickle=False)
    validate(one,events,seeds)
    verify_second(scores,actions,d,shares,seeds)
    ends = [seeds[0],seeds[-1]]
    for seed in ends:
        replay_check(frames,shares,seed,gain,policies)
    means,effects = paired(one)
    two = collapse(scores,METRICS)
    tests = contrasts(one,two)
    matched = effects[effects.contrast.isin([f'matched_{k}' for k in K])]
    exclusions = {p:{row.contrast:len(seeds)-int(row.n)
                     for row in matched[matched.platform==p].itertuples()} for p in PLATFORMS}
    tables = dict(study_i_means=means,study_i_contrasts=effects,temporal=temporal(events),
                  study_ii_means=two.groupby(KEY[1:],as_index=False)[METRICS].mean(),
                  study_ii_contrasts=descriptive(two),tests=tests,diagnostics=diagnose(d,policies),
                  action_means=collapse(actions,LOG).groupby(KEY[1:],as_index=False)[LOG].mean())
    for name,table in tables.items():
        table.to_csv(dest/(name+'.csv'),index=False,float_format='%.12g')
    audit = dict(study=plan['study'],test_seeds_inclusive=ends,complete_paired_seeds=len(seeds),
                 failed_core_seeds=0,matched_exclusions=exclusions,model_sha256=plan['a3_models_sha256'],
                 raw_rows={k:len(t) for k,t in zip(TABLES,frames)},rescored_target_fields=len(scores)*3,
                 counterfactual_samples=d.kind.value_counts().to_dict(),
                 holm_family_sizes=tests.groupby('family').size().to_dict(),
                 replayed_and_compared_with_a3=ends)
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit
