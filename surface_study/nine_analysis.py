"""Seed-paired validation, policy sensitivity and development diagnostics."""
import numpy as np
import pandas as pd

from .analysis import estimate
from . import studies
from .protocol import block
from .target_design import write
from .nine_panel import matrix, validate_panel, ARMS
from .nine_select import panels, read_raw, ranking, thresholds
from .report import swaps, material_summaries, effect_rows
from .study import DESIGNS, KEYS, PLATFORMS, complete, save, read


def paired_matrix(df,codes):
    ix,a,b,c = matrix(df,codes)
    frame = pd.DataFrame((a+b+c)/3,index=ix,columns=codes)
    overall = frame.groupby(['seed','platform']).mean()
    cube = [pd.DataFrame(v,index=ix,columns=codes) for v in (a,b,c)]
    cells = [x.xs('C',level='arm') for x in cube]
    u,v,r = [cube[-1].xs(i,level='arm') for i in ARMS]
    contrasts = {'self':u-v,'peer':v-r,'join_none':cells[0]-cells[2],
                 'join_random':cells[1]-cells[2]}
    derived = {'sw':overall.groupby('seed').mean()}
    for name,d in contrasts.items():
        derived[name] = d.groupby('seed').mean()
        for p in PLATFORMS:
            derived[p+'_'+name] = d.xs(p,level='platform').groupby('seed').mean()
        if name in ('self','peer'):
            k = [d.xs(t,level='target').groupby('seed').mean() for t in KEYS]
            base,single,two = [(k[i]+k[i+3])/2 for i in range(3)]
            derived[name+'_helix'] = (single+two)/2-base
            derived[name+'_turns'] = two-single
            derived[name+'_radial'] = sum(k[i+3]-k[i] for i in range(3))/3
    return overall,derived


def radial_rows(df):
    data = df.copy()
    data['goal'] = data.target.map({k:d.m for k,d in DESIGNS.items()})
    data['width_goal'] = data.target.map({k:d.pooled_std(.5) for k,d in DESIGNS.items()})
    data['bias'] = data.m-data.goal
    data['radius_hit'] = (data.bias.abs()<=.035).astype(float)
    data['width_hit'] = ((data.spread-data.width_goal).abs()<=.03).astype(float)
    idx = ['platform','condition','goal']
    cols = ['m','bias','spread','width_goal','radius_hit','width_hit','hit','sw',
            'resultant','kuiper','crossings','joints','clip','radius_swap','pattern_swap']
    out = data.groupby(idx,as_index=False)[cols].mean()
    pair = data.groupby(['platform','condition','seed','goal']).m.mean().unstack()
    d = pair[.75]-pair[.6]
    delta = pd.DataFrame([dict(platform=b,condition=a,**estimate(g))
                          for (b,a),g in d.groupby(['platform','condition'])])
    delta['gain'] = delta['mean']/.15
    return out,delta


def validation_cells(main,core):
    rows = []
    for code in core:
        for j,label in enumerate([code[:3]+'-1',code[:3]+'-2',code],1):
            data = main[main.code==label]
            tab = data.groupby(['platform','target','arm'],as_index=False).agg(
                n=('sw','size'),sw=('sw','mean'),sd=('sw','std'),crossings=('crossings','mean'),
                joints=('joints','mean'),clip=('clip','mean'),support=('clip','count'))
            tab['condition'] = tab.pop('arm')+str(j)
            rows.append(tab.assign(code=code))
    return pd.concat(rows,ignore_index=True)


def validation(root,cfg,sel):
    seeds,core,subset,extra = panels(cfg,sel)
    main = read_raw(root,'validation')
    validate_panel(main,seeds,core)
    tab = ranking(main,core,*thresholds(cfg,len(seeds)))
    pd.testing.assert_frame_equal(tab,read(root,'validation_grid'))
    if not tab.loc[tab.code==sel['shared'],'eligible'].item():
        raise ValueError('Invalid primary policy')
    cells = validation_cells(main,core)
    np.testing.assert_allclose(cells.groupby('code').sw.mean(),tab.set_index('code').loss.sort_index())
    save(root,'validation_cells',cells)
    scores,measures = paired_matrix(main,core)
    combined = scores.groupby('seed').mean()
    baseline = combined[sel['shared']]
    special = sum(scores.xs(b,level='platform')[sel['platform'][b]] for b in PLATFORMS)/2
    deployed = {'shared':baseline,'third_column':combined[sel['third_column']],
                'platform_specific':special}
    save(root,'deployments',pd.DataFrame([dict(policy=k,sw=v.mean(),**estimate(baseline-v))
                                         for k,v in deployed.items()]))
    save(root,'validation_effects',pd.DataFrame([dict(effect=k,**estimate(m[sel['shared']]))
                                                 for k,m in measures.items()]))
    reactive = main[main.code==sel['shared']].copy()
    reactive['condition'] = reactive.arm+'3'
    save(root,'validation_swaps',swaps(reactive,'sw'))
    out,delta = radial_rows(reactive)
    save(root,'validation_radial',out)
    save(root,'validation_spacing',delta)

    # Only whole paired seeds from the predeclared validation subset.
    if extra:
        more = read_raw(root,'sensitivity')
        validate_panel(more,subset,extra)
        _,extra_measures = paired_matrix(more,extra)
    rows = []
    for effect,m in measures.items():
        x = m.loc[list(subset)]
        if extra:
            x = x.join(extra_measures[effect],validate='one_to_one')
        for code in sorted(set().union(*sel['near'].values())):
            val = x[code]
            shift = estimate(val-x[sel['shared']])
            rows.append(dict(code=code,effect=effect,**estimate(val),
                             difference=shift['mean'],delta_lo=shift['lo'],delta_hi=shift['hi']))
    frame = pd.DataFrame(rows)
    save(root,'near_effects',frame)
    counts = []
    for eps,names in sel['near'].items():
        for effect,t in frame[frame.code.isin(names)].groupby('effect'):
            counts.append(dict(epsilon=float(eps),effect=effect,n=len(subset),policies=len(names),
                               minimum=t['mean'].min(),maximum=t['mean'].max(),
                               positive=(t['mean']>0).sum(),lower_positive=(t.lo>0).sum(),
                               upper_negative=(t.hi<0).sum()))
    save(root,'robustness',pd.DataFrame(counts))


def development(root):
    material_summaries(root,studies.DEVELOPMENT)
    plan = studies.formal_plan(root)
    write(root/'formal_plan.json',plan)
    gains,radial = studies.probability_tables(read(root,'sweep'),block(plan,'development'))
    save(root,'history_probability',gains)
    save(root,'probability_radius',radial)
    df = read(root,'material')
    reactive = df[df.condition.isin(['A3','B3','C3'])]
    save(root,'development_swaps',swaps(reactive,'sw'))
    out,delta = radial_rows(reactive)
    save(root,'development_radial',out)
    save(root,'development_spacing',delta)
    checks = read(root,'history_prefix').query("factor=='radius'")
    result = checks.groupby(['platform','arm'])[['free','contacts','rr_state','rj_state',
                                                'rr_memory','rj_memory','reach','noise']].sum()
    for k,den in [('rr','free'),('rj','contacts')]:
        for f in ('memory','state'):
            result[k+'_'+f+'_rate'] = result[k+'_'+f]/result[den]
    save(root,'activity',result.reset_index())


def replay_patterns(job):
    """Recover signed helical coefficients on exactly the IA constructions."""
    from .policy import route, join
    from .density import release
    from .geometry import on_mold
    from .metrics import DEFAULT, amplitude, score
    from .study import CELLS
    seed,w = job
    rows = []
    for platform,k in CELLS:
        for arm in ARMS:
            h = route(seed,platform,k,arm,w)
            ids = join(h,k,arm,w)
            mat = release(h,on_mold(h,'cylinder'),ids)
            xy = mat.sections(DEFAULT.h)
            rows.append(dict(seed=seed,platform=platform,target=k,condition=arm+'3',
                                 sw=score(mat,{k:DESIGNS[k]})[k],joints=len(ids),
                                 a1=amplitude(xy,DEFAULT.h,1),a2=amplitude(xy,DEFAULT.h,2)))
    return rows


def diagnostics(root,seeds,w,workers):
    from .study import batch
    history = [a+'3' for a in ARMS]
    data = read(root,'material')
    scores = data[data.condition.isin(history)]
    jobs = [(s,w) for s in seeds]
    result = pd.DataFrame([r for group in batch(replay_patterns,jobs,workers) for r in group])
    complete(result,dict(seed=seeds,platform=PLATFORMS,target=KEYS,condition=history))
    idx = ['platform','target','condition']
    cols = ['sw','joints']
    ref,replay = [t.set_index(['seed',*idx])[cols].sort_index() for t in (scores,result)]
    pd.testing.assert_frame_equal(ref,replay,check_dtype=False,atol=3e-12,rtol=0)
    save(root,'patterns',result.groupby(idx,as_index=False)[['a1','a2']].mean())
    contrasts = {a+i+'-'+a+j:{a+i:1,a+j:-1} for a in ARMS for i,j in ('12','13','23')}
    save(root,'joining',effect_rows(data,contrasts))
