"""Orchestrate a held-out run, recheck every family from paired scores, and verify provenance."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from . import formal, training, material, inference, response
from .target_design import write,digest
from .protocol import block
from .study import KEYS,PLATFORMS,complete,read
from .calibration import sensitivity
from .inference import paired_estimates,paired_core
from .prediction import SAMPLES_PER_PATH

ARCHIVE = Path(__file__).parent/'data'/'phase_c'
PUBLISHED = Path(__file__).parent/'data'/'three'
PUBLIC = ('plan.json','trained.json','models.json','evaluation.json','scores.csv.gz',
          *(x+'.csv' for x in ('thresholds','rates','cells','target_gains','performance','stability',
                               'prediction','history','complexity','cross_study','auxiliary','quality','actions',
                               'probability','radial','sensitivity','swaps','response','history_probability',
                               'probability_radius','radial_summary','spacing','joining')))
RAW = ('response_replay.csv','labels.jsonl','selection.csv','selection_counts.csv',*(x+'.csv' for x in formal.FILES))


def equal(a,b,label):
    try:
        assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),
                           check_dtype=False,rtol=2e-7,atol=2e-11)
    except AssertionError as e:
        raise ValueError('Inconsistent '+label) from e


def audit_model(root):
    cfg = json.loads((root/'plan.json').read_text())
    if cfg!=training.plan():
        raise ValueError('Stale policy or split')
    fitted,selected,spec = [json.loads((root/n).read_text()) for n in
                            ('trained.json','models.json','evaluation.json')]
    for item in (fitted,selected):
        for filename,sha in item['files'].items():
            if filename in PUBLIC and digest(root/filename)!=sha:
                raise ValueError('Model artifact changed')
    if (spec['models']!=digest(root/'models.json') or spec['seeds']!=cfg['blocks']['test']
            or spec['conditions']!=material.ALL+formal.PRED):
        raise ValueError('Incorrect test inputs')
    for module,sha in spec['inputs'].items():
        if digest(Path(__file__).with_name(module+'.py'))!=sha:
            raise ValueError('Changed evaluation module: '+module)
    n = len(block(cfg,'training'))*len(training.CELLS)
    thresholds = read(root,'thresholds')
    for kind,count in SAMPLES_PER_PATH.items():
        item = fitted[kind]
        i = selected['indices'][kind]
        v = thresholds[(thresholds.kind==kind)&(thresholds.changes>0)]
        if (int(v.sort_values(['sw','index']).iloc[0]['index'])!=i
            or item['n']!=n*count or item['features']!=training.FEATURES[kind]
            or selected['models'][kind]!={**item['model'],'threshold':item['cutoffs'][i]}
            or selected['quantiles'][kind]!=training.QUANTILES[i]):
            raise ValueError('Model selection mismatch')
        w = np.asarray(item['model']['weights'])
        if (not np.allclose(item['standardized_slopes'],w*item['scale'],rtol=1e-7,atol=1e-12)
                or abs(item['standardized_intercept']-item['model']['intercept']-w@item['center'])>1e-12):
            raise ValueError('Normalization mismatch')
    equal(pd.DataFrame(selected['rates']),read(root,'rates'),'intervention rates')
    return cfg


def audit_public(root):
    cfg = audit_model(root)
    seeds = block(cfg,'test')
    df = pd.read_csv(root/'scores.csv.gz')
    complete(df,dict(seed=seeds,platform=PLATFORMS,target=KEYS,condition=material.ALL+formal.PRED))
    if not np.isfinite(df[['sw','fine']]).all().all():
        raise ValueError('Invalid prediction score')
    for name,frame in paired_estimates(df).items():
        equal(frame,read(root,name),name)
    equal(inference.per_target_gains(df),read(root,'target_gains'),'target estimates')
    keys = ['platform','target','condition']
    actual = df.groupby(keys).sw.agg(['mean','std','size'])
    cells = read(root,'cells').set_index(keys).sort_index()
    if not actual.index.equals(cells.index) or not np.allclose(
            actual.to_numpy(),cells[['sw','sd','n']].to_numpy(),atol=2e-11,rtol=1e-8):
        raise ValueError('Incorrect cell estimates')
    for kind,count in SAMPLES_PER_PATH.items():
        q = read(root,'quality')
        if q[(q.platform=='pooled')&(q.kind==kind)].labels.item()!=len(seeds)*len(training.CELLS)*count:
            raise ValueError('Incomplete counterfactual evaluation')
    return dict(training_seeds=len(block(cfg,'training')),selection_seeds=len(block(cfg,'selection')),
                test_seeds=len(seeds),conditions=len(material.ALL+formal.PRED),
                seed_cell_scores=len(df),label_counts={k:len(block(cfg,'training'))*len(training.CELLS)*v
                                                     for k,v in SAMPLES_PER_PATH.items()},
                test_labels=len(seeds)*len(training.CELLS)*sum(SAMPLES_PER_PATH.values()),
                primary_families=[len(cfg['families'][k]) for k in ['history','prediction']]+[
                    len(cfg['families']['complexity'])*len(cfg['families']['moderators'])])


def audit_raw(root):
    cfg,f,selected = formal.setup(root)
    if json.loads((root/'evaluation.json').read_text())!=formal.evaluation_lock(root):
        raise ValueError('Test implementation or input mismatch')
    with (root/'labels.jsonl').open() as file:
        labels = [json.loads(line) for line in file]
    training.verify_labels(labels,block(cfg,'training'))
    fitted = training.locked(root,'trained.json')
    for k in SAMPLES_PER_PATH:
        ref = training.model_record(labels,k)
        for field in ('center','scale','cutoffs','standardized_slopes'):
            if not np.allclose(ref[field],fitted[k][field],atol=1e-12,rtol=1e-8):
                raise ValueError('Re-fit differs from saved model')
    del labels
    replayed = response.summarize(read(root,'response_replay'),pd.read_csv(root/'scores.csv.gz'),
                                  block(cfg,'test'))
    for table,frame in zip(('swaps','response'),replayed):
        equal(frame,read(root,table),table)
    cutoffs,picks,rates = training.select_cutoffs(read(root,'selection'),read(root,'selection_counts'),
                                                   block(cfg,'selection'))
    equal(cutoffs,read(root,'thresholds'),'selection error')
    equal(rates,read(root,'rates'),'change rates')
    if picks!=selected['indices']:
        raise ValueError('Changed thresholds')
    frames = [read(root,name) for name in formal.FILES]
    formal.check_frames(frames,block(cfg,'test'),f)
    gains,radial = inference.probability_tables(frames[1],block(cfg,'test'))
    equal(gains,read(root,'history_probability'),'probability interactions')
    equal(radial,read(root,'probability_radius'),'probability stratification')
    equal(paired_core(pd.concat([frames[0],frames[5]],ignore_index=True)),
          pd.read_csv(root/'scores.csv.gz'),'published paired scores')
    equal(sensitivity(frames[3]),read(root,'sensitivity'),'sensitivity')
    equal(inference.action_summary(frames[6]),read(root,'actions'),'deployment decisions')
    equal(inference.summarize_diagnostics(frames[-1]),read(root,'quality'),'counterfactual metrics')


def finish(root,workers=6):
    root = Path(root)
    inference.summarize(root)
    from .study import save
    save(root,'sensitivity',sensitivity(read(root,'history_prefix')))
    if not (root/'response_replay.csv').exists():
        response.run(root,training.plan(),formal.setup(root)[2],workers)
    replayed = response.summarize(read(root,'response_replay'),pd.read_csv(root/'scores.csv.gz'),
                                  block(training.plan(),'test'))
    for table,frame in zip(('swaps','response'),replayed):
        save(root,table,frame)
    audit_raw(root)
    summary = audit_public(root)
    write(root/'complete.json',dict(summary=summary,published={k:digest(root/k) for k in PUBLIC},
                                    raw={k:digest(root/k) for k in RAW}))
    return summary


def check(root=None):
    full = root is not None
    root = Path(root) if full else PUBLISHED
    manifest = json.loads((root/'complete.json').read_text())
    for key,names in [('published',PUBLIC),('raw',RAW)]:
        if set(manifest[key])!=set(names):
            raise ValueError('Incomplete '+key+' file list')
        if full or key=='published':
            for name in names:
                if digest(root/name)!=manifest[key][name]:
                    raise ValueError('Changed file: '+name)
    if full:
        audit_raw(root)
    summary = audit_public(root)
    if summary!=manifest['summary']:
        raise ValueError('Incorrect phase totals')
    return summary


def run(root,workers,resume=False):
    root = Path(root)
    if workers<1:
        raise ValueError('Use a positive worker count')
    if not resume:
        training.train(root,workers)
        training.select(root,workers)
        print('Preflight',formal.preflight(root),flush=True)
    elif not (root/'evaluation.json').exists():
        raise ValueError('A frozen evaluation is required to resume')
    formal.formal(root,workers)
    return finish(root,workers)


def publish(root):
    """Only copy validated numerical summaries. Retain the historical panel."""
    import shutil
    root = Path(root)
    result = check(root)
    PUBLISHED.mkdir(exist_ok=False)
    for name in (*PUBLIC,'complete.json'):
        shutil.copyfile(root/name,PUBLISHED/name)
    if check()!=result:
        raise ValueError('Formal publication mismatch')
    return result
