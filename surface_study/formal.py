"""Locked closed-loop evaluation. Compare both prediction channels on the same physical trials."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

from . import material
from .policy import LinearWeights, fields, reference_slots
from .prediction import route, join
from .quadrature import measure
from .prediction import Policy, labels, random_intervention
from .controls import paired_random, target_matched, DRAWS
from .protocol import block
from .task import B,SENSE,W,H,distance
from .study import (CELLS, KEYS, PLATFORMS, batch, save, complete, read, MEASURES)
from .training import baseline, locked, plan, TOL, CONTROL
from .target_design import digest, write
from .geometry import on_mold
from .replay import verify_history
from .density import release

PRED = ['PR','PJ','PR+PJ',CONTROL,'RandomK','TargetK','CombinedK','CombinedTK']
MATCHES = {'PJ':('RandomK','TargetK'),'PR+PJ':('CombinedK','CombinedTK')}
AUDIT = ['C3','PR','PJ','PR+PJ',CONTROL]
EXTRA_FILES = ['predictive','interventions','predictive_draws','diagnostics']
SCHEMA = ['total','covered','changed','abs_error','squared_error','nonzero','correct',
          'covered_nonzero','covered_correct','successful_changes','realized_gain','null_mae']


def diagnostic(row,model):
    """On-policy C3 labels are diagnostic only. Never feed them to the controller."""
    truth = row['delta']
    pred = model.predict(row['features'])
    covered = abs(pred)>model.threshold
    changed = covered and ((pred<0)!=row['first'])
    gain = row['baseline']-row['alternative'] if changed else 0.
    nonzero = abs(truth)>TOL
    correct = nonzero and pred*truth>0
    return dict(total=1,covered=int(covered),changed=int(changed),abs_error=abs(truth-pred),
                squared_error=(truth-pred)**2,nonzero=int(nonzero),correct=int(correct),
                covered_nonzero=int(covered and nonzero),covered_correct=int(covered and correct),
                successful_changes=int(gain>TOL),realized_gain=gain,null_mae=abs(truth))


class Decision:
    def __init__(self,kind,model=None,random=None):
        self.kind,self.model,self.random = kind,model,random
        self.count = self.changed = self.covered = 0

    def __call__(self,key,features,default):
        self.count+=1
        decision = default
        if self.random is not None:
            decision = self.random(key,features,default)
        elif self.model is not None:
            if abs(self.model.predict(features))>self.model.threshold:
                self.covered+=1
            choices = (-1,1) if self.kind=='PR' else (True,False)
            decision = self.model.act(features,default,*choices)
        self.changed+=int(decision!=default)
        return decision


def join_audit(h,k,w,ids,log):
    """Rebuild the density of actually installed clips, including all downstream changes."""
    selected = set(ids)
    density = Counter()
    d,g = fields(k)
    slots = reference_slots(h.seed,k)
    if len(log)!=len(h.contacts) or len(ids)!=len(selected):
        raise ValueError('Incomplete contact replay')
    for i,(c,entry) in enumerate(zip(h.contacts,log)):
        key,owner,rho,demand,score,taken = entry
        if (key,owner,taken)!=(i,c.i%B,i in selected) or demand!=d[c.u][c.v]:
            raise ValueError('Mismatched material event')
        progress = (c.v+.5)/H
        if c.i//B%2:
            progress = 1-progress
        error = progress*slots[c.i][c.u][c.v]-distance(c.u+.5,int(h.uv[c.i,0,0]))
        if rho!=density[c.u,c.v]/(SENSE+1) or abs(score-w.joint_score(rho,demand,g[c.u][c.v],error))>1e-12:
            raise ValueError('Nonlocal or stale clip input')
        if taken:
            for j in range(-SENSE,SENSE+1):
                density[(c.u+j)%W,c.v]+=SENSE+1-abs(j)


def deployment(seed,b,k,w,models,rates,base,preflight=False):
    """All matched controls reuse the deployment path, with a fresh clip field."""
    meta = dict(seed=seed,platform=b,target=k)
    stats,counts,draws = [],[],[]
    paths = {}
    for name in ('C3','PR',CONTROL):
        callback = Decision('PR',models['PR'] if name=='PR' else None,
                            random_intervention(seed,rates) if name==CONTROL else None)
        log = []
        h = route(seed,b,k,'C',w,decide=callback,audit=log)
        verify_history(h,'C',log)
        opportunities = sum(len(opts)==2 and not noisy
                            for *_,opts,noisy,pref,ranks,action in log)
        if callback.count!=opportunities:
            raise ValueError('Intervention outside an admissible decision')
        paths[name] = (h,on_mold(h,'cylinder'),callback)
    for name in AUDIT:
        key = 'C3' if name=='PJ' else 'PR' if name=='PR+PJ' else name
        h,mold,pr = paths[key]
        pj = Decision('PJ',models['PJ'] if name in MATCHES else None)
        log = []
        ids = join(h,k,'C',w,decide=pj,audit=log)
        join_audit(h,k,w,ids,log)
        if pj.count!=len(h.contacts):
            raise ValueError('Missing joining opportunity')
        def evaluate(picked):
            return measure(release(h,mold,picked),k,len(h.contacts),len(picked),fine=True)
        metrics = evaluate(ids)
        counts.append(dict(**meta,condition=name,rr_n=pr.count,rr_changed=pr.changed,
                           rr_covered=pr.covered,rj_n=pj.count,rj_changed=pj.changed,
                           rj_covered=pj.covered,joints=len(ids)))
        if name=='C3':
            if any(metrics[x]!=base[x] for x in ('sw','fine','crossings','joints')):
                raise ValueError('Disabled interventions failed to recover Study I C3')
            if preflight:
                ref = route(seed,b,k,'C',w)
                if not np.array_equal(ref.uv,h.uv) or ids!=join(ref,k,'C',w):
                    raise ValueError('No-op decisions changed the path or joints')
            continue
        stats.append(dict(**meta,condition=name,**metrics))
        if name in MATCHES:
            random_name,target_name = MATCHES[name]
            group = []
            for i,picked in enumerate(paired_random(h,len(ids),DRAWS)):
                obs = evaluate(picked)
                group.append(obs)
                draws.append(dict(**meta,condition=random_name,draw=i,**obs))
            stats.append(dict(**meta,condition=random_name,
                              **{x:np.mean([a[x] for a in group]) for x in metrics}))
            stats.append(dict(**meta,condition=target_name,**evaluate(target_matched(h,k,len(ids)))))
    # Score counterfactual signs after the complete deployments. Never update a model.
    examples = labels(seed,b,k,w)
    if any(row['baseline']!=base['sw'] for row in examples):
        raise ValueError('Counterfactual reference differs from the frozen C3')
    diagnostic_rows = []
    for row in examples:
        kind = row['kind']
        diagnostic_rows.append(dict(**meta,kind=kind,address=str(row['key']),first=int(row['first']),
                                    prediction=models[kind].predict(row['features']),delta=row['delta'],
                                    **diagnostic(row,models[kind])))
    return stats,counts,draws,diagnostic_rows


def one(job):
    seed,f,selected,preflight = job
    w = LinearWeights(**f['weights'])
    models = {k:Policy(**v) for k,v in selected['models'].items()}
    study_i = material.one((seed,f),measure=measure)
    base = {(row['platform'],row['target']):row for row in study_i[0] if row['condition']=='C3'}
    groups = [[] for _ in EXTRA_FILES]
    for b,k in CELLS:
        rates = {(v['stage'],v['direction']):v['rate'] for v in selected['rates'] if v['platform']==b}
        outputs = deployment(seed,b,k,w,models,rates,base[b,k],preflight)
        for part,rows in zip(groups,outputs):
            part.extend(rows)
    return (*study_i,*groups)


def setup(root):
    root = Path(root)
    cfg,f = baseline()
    if json.loads((root/'plan.json').read_text())!=plan():
        raise ValueError('Phase C inputs changed')
    locked(root,'trained.json')
    selected = locked(root,'models.json')
    return cfg,f,selected


def preflight(root):
    cfg,f,sel = setup(root)
    seed = cfg['blocks']['development'][0]
    outputs = one((seed,f,sel,True))
    check_frames([pd.DataFrame(v) for v in outputs],[seed],f)
    return dict(seed=seed,counts=[len(v) for v in outputs])

FILES = [*material.FILES,*EXTRA_FILES]


def check_frames(frames,seeds,f):
    from .phase_b import audit_prefix
    from .prediction import SAMPLES_PER_PATH
    material.check_material(frames[:5],seeds)
    audit_prefix(frames[3],seeds,'ABC')
    a,sweep,profiles,prefix,draws,v,c,d,l = frames
    common = dict(seed=seeds,platform=PLATFORMS,target=KEYS)
    complete(v,dict(**common,condition=PRED))
    complete(c,dict(**common,condition=AUDIT))
    complete(d,dict(**common,condition=['RandomK','CombinedK'],draw=range(DRAWS)))
    if (l.duplicated([*common,'kind','address']).any() or not np.isfinite(l[SCHEMA]).all().all()
            or set(l.kind)!=set(SAMPLES_PER_PATH)):
        raise ValueError('Invalid test labels')
    for k,n in SAMPLES_PER_PATH.items():
        sizes = l[l.kind==k].groupby(list(common)).size()
        if len(sizes)!=len(seeds)*len(CELLS) or not (sizes==n).all():
            raise ValueError('Missing test labels')
    both = pd.concat([a,v],ignore_index=True)
    if (not np.isfinite(both[[m for m in MEASURES if m!='clip']+['fine']]).all().all()
            or (both.joints>both.crossings).any() or (both.joints<0).any()
            or not np.isfinite(both[both.crossings>0]["clip"]).all()):
        raise ValueError('Invalid released construction')
    ix = list(common)
    view = both.set_index(ix+['condition']).sort_index()
    for name in AUDIT:
        x = c[c.condition==name].set_index(ix).sort_index()
        y = view.xs(name,level='condition')
        if (not np.array_equal(x.rj_n,y.crossings) or not np.array_equal(x.joints,y.joints)
              or (x.rr_changed>x.rr_n).any() or (x.rj_changed>x.rj_n).any()):
            raise ValueError('Incomplete intervention data')
    for name,(rand,tk) in MATCHES.items():
        ref = view.xs(name,level='condition')
        for alt in (rand,tk):
            for col in ('joints','crossings'):
                if not np.array_equal(ref[col],view.xs(alt,level='condition')[col]):
                    raise ValueError('Mismatched control')
        sample = d[d.condition==rand].groupby(ix)
        if (not np.array_equal(ref.joints,sample.joints.min())
                or not np.array_equal(ref.joints,sample.joints.max())
                or not np.allclose(sample.sw.mean(),view.xs(rand,level='condition').sw,atol=2e-12,rtol=0)):
            raise ValueError('Mismatched random control')
    for b,p in f['best_fixed'].items():
        u = sweep[(sweep.platform==b)&(sweep.arm=='C')&(sweep.percent==p)]
        if not np.allclose(u.set_index(ix).sort_index().sw,
                           a[(a.platform==b)&(a.condition=='BestFixed')].set_index(ix).sort_index().sw):
            raise ValueError('Incorrect fixed baseline')


def evaluation_lock(root):
    from .task import STREAMS
    cfg,f,sel = setup(root)
    modules = ['formal','training','prediction','policy','geometry','release','targets','density',
               'task','controls','material','metrics','study','protocol','replay','calibration',
               'quadrature','studies','response','analysis','report','inference']
    return dict(seeds=cfg['blocks']['test'],models=digest(root/'models.json'),
                inputs={m:digest(Path(__file__).with_name(m+'.py')) for m in modules},
                files=FILES,conditions=material.ALL+PRED,streams=STREAMS)


def formal(root,workers):
    """Completed chunks can only resume with the identical frozen inputs."""
    from concurrent.futures import ProcessPoolExecutor
    root = Path(root)
    cfg,f,sel = setup(root)
    lock = evaluation_lock(root)
    marker = root/'evaluation.json'
    if marker.exists():
        if json.loads(marker.read_text())!=lock:
            raise ValueError('Do not alter inputs after opening the test block')
    else:
        write(marker,lock)
    seeds = block(cfg,'test')
    parts = root/'parts'
    parts.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i in range(0,len(seeds),24):
            chunk = seeds[i:i+24]
            folder = parts/str(chunk[0])
            folder.mkdir(exist_ok=True)
            if (folder/'done.json').exists():
                locked(folder,'done.json')
                continue
            groups = [[] for _ in FILES]
            for obj in pool.map(one,[(s,f,sel,False) for s in chunk]):
                for dst,entries in zip(groups,obj):
                    dst.extend(entries)
            frames = list(map(pd.DataFrame,groups))
            check_frames(frames,chunk,f)
            for key,frame in zip(FILES,frames):
                save(folder,key,frame)
            write(folder/'done.json',dict(files={k+'.csv':digest(folder/(k+'.csv')) for k in FILES}))
            print('Verified formal seeds',i+len(chunk),'/',len(seeds),flush=True)
    for name in FILES:
        with (root/(name+'.csv')).open('wb') as output:
            for s in seeds[::24]:
                content = (parts/str(s)/(name+'.csv')).read_bytes()
                output.write(content if s==seeds[0] else content.split(b'\n',1)[1])
