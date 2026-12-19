"""Selection on calibration seeds only, then independent deployment and prefix checks."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd

from .controls import coins, PERCENT
from .protocol import GRID, LIMITS, block, load, SELECTION, PREVIOUS_POLICY
from .study import (DESIGNS, KEYS, CELLS, OPPOSITE, NEIGHBORS, PLATFORMS, MEASURES,
                    batch, save, read, measure, complete, curves)
from .policy import route, join, reactive, fields, joint_state
from .replay import verify_history, expected_joints
from .task import B, H, SENSE, PASSES
from .geometry import on_mold
from .density import release
from .metrics import score
from .target_design import digest, write

COSTS = ['radius_swap','pattern_swap']
DEPLOYS = ['shared','error_only','by_platform','by_target','by_cell']


def passes(row):
    return (row.resultant <= LIMITS['resultant'] and row.kuiper <= LIMITS['kuiper']
            and LIMITS['clip_min'] <= row.clip <= LIMITS['clip_max']
            and row.radius_swap > LIMITS['radius_swap']
            and row.pattern_swap > LIMITS['pattern_swap'])


def active(w):
    return bool((w.beta_r or w.gradient_r or w.interact_r)
                and (w.beta_j or w.gradient_j or w.interact_j)
                and w.gamma_r and w.gamma_j)


RATES = ['rr_radius','rr_pattern','rj_radius','rj_pattern']


def target_passes(row):
    rule = SELECTION['target_only']
    return (rule['clip_min'] <= row.a_clip <= rule['clip_max'] and
            all(rule['min_flip'] <= getattr(row,c) <= 1. for c in RATES))


def masked_data(root,seeds):
    frames = []
    for arm in 'AB':
        frame = read(root,'calibration_'+arm)
        complete(frame,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=[arm],condition=list(GRID)))
        frames.append(frame)
    return frames


def choose(df,a,b):
    ix = ['condition','platform']
    by = df.groupby(ix)[MEASURES+COSTS].mean().rename(columns={'sw':'sw_C'})
    by['sw_A'] = a.groupby(ix).sw.mean()
    by['sw_B'] = b.groupby(ix).sw.mean()
    by['a_clip'] = a.groupby(ix)['clip'].mean()
    totals = a.groupby(ix)[['free','crossings',*RATES]].sum()
    for col in RATES:
        denom = totals.free if col.startswith('rr') else totals.crossings
        by[col] = totals[col]/(denom*(2 if col.endswith('pattern') else 1))
    by['sw'] = (by.sw_A+by.sw_B+by.sw_C)/3
    by = by.reset_index()
    by['pass_C'] = [passes(r) and active(GRID[r.condition]) for r in by.itertuples()]
    by['pass_A'] = [target_passes(r) for r in by.itertuples()]
    by['pass_cell'] = by.pass_C & by.pass_A
    groups = by.groupby('condition')
    table = groups.mean(numeric_only=True).drop(columns=['pass_cell'])
    table[['pass_A','pass_C','eligible']] = groups[['pass_A','pass_C','pass_cell']].all()
    table = table.reset_index().sort_values(['sw','condition'])
    pool = table[table.eligible]
    if pool.empty:
        raise ValueError('No eligible shared baseline on calibration data')
    keys = ['platform','target','condition','sw']
    abc = pd.concat([frame[keys] for frame in (a,b,df)],ignore_index=True)
    def best(cols):
        tab = abc.groupby([*cols,'condition']).sw.mean().reset_index()
        return tab.sort_values(['sw','condition']).drop_duplicates(cols).set_index(cols).condition
    pb,tk,both = best(['platform']),best(['target']),best(['platform','target'])
    selections = {p:{k:dict(shared=pool.iloc[0].condition,error_only=table.iloc[0].condition,
                             by_platform=pb[p],by_target=tk[k],by_cell=both[p,k])
                     for k in KEYS} for p in PLATFORMS}
    return table,by,selections


def fixed_one(job):
    seed,policy = job
    rows = []
    for b,k in CELLS:
        h = route(seed,b,k,'C',GRID[policy])
        mold,u = on_mold(h,'cylinder'),coins(h)
        for p in PERCENT:
            ids = np.flatnonzero(u<p/100).tolist()
            val = score(release(h,mold,ids),{k:DESIGNS[k]})[k]
            rows.append(dict(seed=seed,platform=b,target=k,percent=p,sw=val))
    return rows


def select(root,workers):
    root = Path(root)
    cfg = load(root)
    seeds = block(cfg,'calibration')
    data = read(root,'calibration')
    complete(data,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=['C'],condition=list(GRID)))
    tab,by,selection = choose(data,*masked_data(root,seeds))
    save(root,'grid',tab)
    save(root,'grid_platform',by)
    winner = tab[tab.eligible].iloc[0].condition
    print('Selected',winner,'eligible',len(tab[tab.eligible]),flush=True)
    jobs = [(s,winner) for s in seeds]
    fixed = pd.DataFrame([r for group in batch(fixed_one,jobs,workers) for r in group])
    complete(fixed,dict(seed=seeds,platform=PLATFORMS,target=KEYS,percent=PERCENT))
    save(root,'fixed_runs',fixed)
    means = fixed.groupby(['platform','percent'],as_index=False).sw.mean()
    save(root,'fixed_grid',means)
    best = means.sort_values(['sw','percent']).drop_duplicates('platform')
    selected = dict(shared=winner,weights=cfg['grid'][winner],deploy=selection,
                    best_fixed=dict(zip(best.platform,best.percent)),
                    files={f:digest(root/f) for f in ('protocol.json','calibration.csv','calibration_A.csv',
                                                      'calibration_B.csv','fixed_runs.csv',
                                                      'fixed_grid.csv','grid.csv','grid_platform.csv')})
    write(root/'selected.json',selected)
    return selected


def locked(root):
    root = Path(root)
    cfg = load(root)
    selection = json.loads((root/'selected.json').read_text())
    if any(digest(root/f)!=v for f,v in selection['files'].items()):
        raise ValueError('Calibration inputs changed')
    if selection['weights'] != cfg['grid'][selection['shared']]:
        raise ValueError('Weight mismatch')
    return cfg,selection

def checked_join(h,k,arm,w):
    audit = []
    ids = join(h,k,arm,w,audit=audit)
    d,g = fields(k)
    demand = [d[c.u][c.v] for c in h.contacts]
    gradients = [g[c.u][c.v] for c in h.contacts]
    if ids != expected_joints(h,demand,arm,w,gradients,target=k):
        raise ValueError('Clip replay disagrees')
    return ids,audit


def prefix(h,k,arm,w,log,audit):
    """Re-evaluate alternative targets on the original prefix, never propagate a flip."""
    from .policy import LinearWeights
    from .replay import linear_prefix
    if isinstance(w,LinearWeights):
        return linear_prefix(h,k,arm,w,log,audit)
    verify_history(h,arm,log)
    others = [OPPOSITE[k],*NEIGHBORS[k]]
    rules = [reactive(x,w) for x in [k,*others]]
    counts = Counter()
    rr,dr,rj,dj = (np.zeros(3) for _ in range(4))
    for owner,lap,r,t,x,band,seen,opts,noise,pref,ranks,action in log:
        if len(opts)==1:
            counts['reach']+=1
            continue
        if noise:
            counts['noise']+=1
            continue
        counts['free']+=1
        anchor = int(h.uv[B*lap+owner,0,0])
        ps = [sum((1-abs(x+.5*s-q)/(SENSE+1))**2 for q in seen) for s in opts]
        def margin(rule,mask=False):
            a,b = [round(-w.gamma_r*p+w.b_r*(s==pref)+rule(anchor,x,band,s,p),9)
                   for s,p in zip(opts,[0.,0.] if mask else ps)]
            return b-a
        def pick(gap):
            return pref if gap==0 else (1 if gap>0 else -1)
        base = margin(rules[0])
        if base!=ranks[1][0]-ranks[0][0] or pick(base)!=action:
            raise ValueError('Routing replay disagrees with action')
        counts['rr_memory']+=int(pick(margin(rules[0],True))!=action)
        for i,rule in enumerate(rules[1:]):
            gap = margin(rule)
            rr[i] += int(pick(gap)!=action)
            dr[i] += abs(gap-base)
    if sum(counts[k] for k in ['reach','noise','free'])!=B*PASSES*H:
        raise ValueError('Incomplete routing opportunities')
    for c,(_,_,density,demand,base,choice) in zip(h.contacts,audit):
        state = joint_state(c, int(h.uv[c.i,0,0]))
        counts['rj_memory']+=int((w.joint_score(0,demand,rules[0].gradient[c.u][c.v],*state)>0)!=choice)
        for i,rule in enumerate(rules[1:]):
            val = w.joint_score(density,rule.contrast[c.u][c.v],rule.gradient[c.u][c.v],*state)
            rj[i] += int((val>0)!=choice)
            dj[i] += abs(val-base)
    return [dict(target=k,alternate=alt,arm=arm,factor='radius' if i==0 else 'pattern',
                 **{key:counts[key] for key in ('reach','noise','free','rr_memory','rj_memory')},
                 contacts=len(h.contacts),rr_flips=int(rr[i]),rj_flips=int(rj[i]),
                 rr_gap=dr[i],rj_gap=dj[i]) for i,alt in enumerate(others)]


def path_signature(h,ids):
    clips = {(c.i,c.a,c.j,c.b) for c in (h.contacts[i] for i in ids)}
    return h.uv[:,:,0],clips


def compare_paths(records,paths):
    for r in records:
        a,ca = paths[r['target']]
        b,cb = paths[r['alternate']]
        r['path_changed'] = int(not np.array_equal(a,b))
        r['slot_fraction'] = np.mean(a[:,1:]!=b[:,1:])
        r['clip_changed'] = int(ca!=cb)
        r['clip_difference'] = len(ca^cb)


def validate_one(job):
    seed,selection = job
    rows,all_checks = [],[]
    for b in PLATFORMS:
        paths,checks = {},[]
        for k in KEYS:
            cache = {}
            for name in DEPLOYS:
                code = selection['deploy'][b][k][name]
                if code not in cache:
                    w = GRID[code]
                    log = [] if name=='shared' else None
                    h = route(seed,b,k,'C',w,audit=log)
                    ids,audit = checked_join(h,k,'C',w)
                    if log is not None:
                        checks.extend(prefix(h,k,'C',w,log,audit))
                        paths[k] = path_signature(h,ids)
                    mat = release(h,on_mold(h,'cylinder'),ids)
                    cache[code] = measure(mat,k,len(h.contacts),len(ids),cross=True,fine=True)
                rows.append(dict(seed=seed,platform=b,target=k,condition=name,code=code,**cache[code]))
        compare_paths(checks,paths)
        all_checks.extend(dict(seed=seed,platform=b,**r) for r in checks)
    return rows,all_checks


def sensitivity(df):
    groups = ['platform','arm','target','factor']
    parts = []
    for keys,v in df.groupby(groups):
        out = dict(zip(groups,keys))
        out.update(n=v.seed.nunique(),comparisons=len(v))
        for k in ['reach','noise','free','contacts','path_changed','slot_fraction',
                  'clip_changed','clip_difference']:
            out[k] = v[k].mean()
        for k,den in [('rr','free'),('rj','contacts')]:
            n = v[den].sum()
            for suffix in ('flips','gap','memory'):
                col = k+'_'+suffix
                out[col] = v[col].sum()/n if n else np.nan
        parts.append(out)
    return pd.DataFrame(parts)


def validate_arms(job):
    """Match the new and previous shared policies on the untouched validation seeds."""
    seed,selection = job
    rows,checks = validate_one(job)
    records = [dict(arm='C', **row) for row in rows]
    target_log = []
    for b in PLATFORMS:
        for arm in 'ABC':
            names = ['previous'] if arm=='C' else [*DEPLOYS,'previous']
            paths,logs = {},{}
            for k in KEYS:
                cache = {}
                for name in names:
                    code = PREVIOUS_POLICY if name=='previous' else selection['deploy'][b][k][name]
                    audit_a = arm=='A' and name in ('shared','previous')
                    if code not in cache or audit_a:
                        w = GRID[code]
                        log = [] if audit_a else None
                        h = route(seed,b,k,arm,w,audit=log)
                        ids,audit = checked_join(h,k,arm,w)
                        if audit_a:
                            logs.setdefault(name,[]).extend(prefix(h,k,arm,w,log,audit))
                            paths.setdefault(name,{})[k] = path_signature(h,ids)
                        mat = release(h,on_mold(h,'cylinder'),ids)
                        cache[code] = measure(mat,k,len(h.contacts),len(ids),cross=True,fine=True)
                    records.append(dict(seed=seed,platform=b,target=k,condition=name,
                                        arm=arm,code=code,**cache[code]))
            for name,items in logs.items():
                compare_paths(items,paths[name])
                target_log.extend(dict(seed=seed,platform=b,condition=name,**r) for r in items)
    return records,checks,target_log


def target_rates(arms,logs):
    rows = []
    for (name,b),v in logs.groupby(['condition','platform']):
        a = arms[(arms.arm=='A') & (arms.platform==b) & (arms.condition==name)]
        row = dict(condition=name,platform=b,a_clip=a['clip'].mean(),all_clip=a.all_clip.mean())
        for factor in ('radius','pattern'):
            x = v[v.factor==factor]
            for action,den in [('rr','free'),('rj','contacts')]:
                n = x[den].sum()
                row[action+'_'+factor] = x[action+'_flips'].sum()/n if n else np.nan
            row['path_'+factor] = x.path_changed.mean()
        rows.append(row)
    result = pd.DataFrame(rows)
    result['pass_A'] = [target_passes(row) for row in result.itertuples()]
    return result


def validation_flags(val,audit,rates):
    a = val[val.condition=='shared'].groupby('platform')[MEASURES+COSTS].mean().reset_index()
    flags = {}
    for row in a.itertuples():
        b = row.platform
        v = audit[(audit.platform==b)&(audit.arm=='C')]
        t = rates[(rates.condition=='shared')&(rates.platform==b)]
        flags[b] = bool(passes(row) and v.rr_flips.sum()>0 and v.rj_flips.sum()>0
                        and len(t)==1 and target_passes(t.iloc[0]))
    return flags


def gate(val,audit,rates):
    flags = validation_flags(val,audit,rates)
    if set(flags)!=set(PLATFORMS) or not all(flags.values()):
        raise ValueError('Shared policy failed validation. Preserve the held-out data: '+str(flags))
    return flags


def validate(root,workers,*,diagnostic=False):
    from .phase_b import audit_prefix
    root = Path(root)
    cfg,sel = locked(root)
    seeds = block(cfg,'validation')
    rows,checks,logs = [],[],[]
    for a,c,t in batch(validate_arms,[(s,sel) for s in seeds],workers):
        rows.extend(a)
        checks.extend(c)
        logs.extend(t)
    arms,audit,log = pd.DataFrame(rows),pd.DataFrame(checks),pd.DataFrame(logs)
    complete(arms,dict(seed=seeds,platform=PLATFORMS,target=KEYS,arm=list('ABC'),
                       condition=[*DEPLOYS,'previous']))
    audit_prefix(audit,seeds,'C')
    for name in ('shared','previous'):
        audit_prefix(log[log.condition==name],seeds,'A')
    df = arms[(arms.arm=='C')&(arms.condition!='previous')].drop(columns='arm')
    rates = target_rates(arms,log)
    save(root,'arm_validation',arms)
    save(root,'target_prefix',log)
    save(root,'target_rates',rates)
    save(root,'target_sensitivity',sensitivity(log[log.condition=='shared']))
    save(root,'validation',df)
    save(root,'validation_prefix',audit)
    save(root,'sensitivity',sensitivity(audit))
    save(root,'validation_cells',curves(df))
    flags = validation_flags(df,audit,rates)
    if diagnostic and not all(flags.get(b,False) for b in PLATFORMS):
        return None
    return freeze(root,sel,df,audit,rates)


def freeze(root,sel,df,audit,rates):
    record = dict(name='C3',policy=sel['shared'],weights=sel['weights'],best_fixed=sel['best_fixed'],
                  validated=gate(df,audit,rates),targets=digest(Path(__file__).parent/'config/targets.json'),
                  files={f:digest(root/f) for f in ('protocol.json','selected.json','validation.csv',
                                                    'validation_prefix.csv','arm_validation.csv',
                                                    'target_prefix.csv','target_rates.csv')})
    write(root/'frozen.json',record)
    return record


def fine_one(job):
    from .study import FINE
    seed,code = job
    rows = []
    for b,k in CELLS:
        w = GRID[code]
        h = route(seed,b,k,'C',w)
        ids = join(h,k,'C',w)
        mat = release(h,on_mold(h,'cylinder'),ids)
        keys = [k,OPPOSITE[k],*NEIGHBORS[k]]
        costs = score(mat,{t:DESIGNS[t] for t in keys},FINE)
        rows.append(dict(seed=seed,platform=b,target=k,condition='shared',sw=costs[k],
                         radius_swap=costs[keys[1]]-costs[k],
                         pattern_swap=np.mean([costs[t]-costs[k] for t in keys[2:]]),
                         **{'cost_'+j:v for j,v in costs.items()}))
    return rows


def fine_check(root,workers):
    cfg,sel = locked(root)
    seeds = block(cfg,'validation')
    jobs = [(s,sel['shared']) for s in seeds]
    df = pd.DataFrame([r for part in batch(fine_one,jobs,workers) for r in part])
    keys = ['seed','platform','target']
    actual = read(root,'validation').query("condition=='shared'").set_index(keys).fine
    if not np.allclose(actual.sort_index(),df.set_index(keys).sw.sort_index(),atol=1.e-10,rtol=0):
        raise ValueError('Failed independent fine replay')
    save(root,'fine_replay',df)
