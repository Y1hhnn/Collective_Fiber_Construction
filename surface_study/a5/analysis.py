"""A5 descriptive paired estimates. Failed attempts remain in the completion tables."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .experiments import design
from .common import seeds,PAIRS,PASSES,B,H
from .run import layouts
from .tracks import verify,example
from ..a1.model import TARGETS
from ..a1.validate import interval

GROUP = ['geometry','platform','setting']
ID = ['seed',*GROUP,'condition']
METRICS = ['tv','swap',*TARGETS]


def scores(dest,part):
    df = pd.read_csv(dest/(part+'.csv'))
    f = np.load(dest/(part+'.npy'),allow_pickle=False)
    grid = [(s,g,p,m,c,t) for s in seeds(part) for g,p,m in layouts(part)
            for c in 'ABCDEF' for t in (['blind'] if c in 'AB' else TARGETS)]
    if (len(df)!=len(grid) or set(df[ID+['target']].itertuples(index=False,name=None))!=set(grid)
            or f.shape!=(len(df),2,4,4) or not df.status.isin(['complete','blocked','timeout']).all()):
        raise ValueError('Incomplete A5 block')
    ok = df.status=='complete'
    if (not ok[df.setting=='point'].all() or not np.isnan(f[~ok]).all() or not np.isfinite(f[ok]).all()
            or np.min(f[ok])<0 or not np.allclose(f[ok].sum((1,2,3)),1.,atol=1e-9,rtol=0)
            or df[ok].path.isna().any() or not df.loc[ok,'clips'].between(0,df.loc[ok,'crossings']).all()):
        raise ValueError('Missing construction or invalid mass')
    idx = ['seed',*GROUP,'target']
    for col in ('path','status','crossings'):
        w = df[df.target!='blind'].pivot(index=idx,columns='condition',values=col)
        if not w.C.equals(w.E) or not w.D.equals(w.F):
            raise ValueError('Joining changed a routing trajectory')
    fields = []
    for key,d in df.groupby(ID):
        s,g,p,m,c = key
        if not (d.status=='complete').all():
            continue
        a = f[d.index]
        if c in 'AB':
            a = np.repeat(a,3,axis=0)
        else:
            a = f[d.reset_index().set_index('target').loc[list(TARGETS),'index']]
        errors = 50*np.abs(a[:,None]-design(g)[None]).sum((2,3,4))
        tv = errors.diagonal()
        swap = (errors[1,2]+errors[2,1]-tv[1]-tv[2])/2
        if (c in 'AB' and abs(swap)>1e-9) or abs(swap)>10+1e-8:
            raise ArithmeticError('Invalid target swap')
        fields.append(dict(zip(ID,key),**dict(zip(TARGETS,tv)),tv=tv.mean(),swap=swap))
    return df,pd.DataFrame(fields)


def effects(d):
    rows = []
    for (g,p,m),sub in d.groupby(GROUP):
        for metric in METRICS:
            v = sub.pivot(index='seed',columns='condition',values=metric)
            for a,b in PAIRS:
                for s,x in (v[b]-v[a]).dropna().items():
                    rows.append(dict(seed=s,geometry=g,platform=p,setting=m,contrast=b+'-'+a,
                                     metric=metric,value=x))
    return pd.DataFrame(rows)


def estimates(part,d):
    e = effects(d)
    out = []
    def add(g,p,m,c,k,x):
        v = x.dropna()
        stats = interval(v) if len(v)>1 else dict(n=len(v),mean=v.mean(),lo=np.nan,hi=np.nan)
        out.append(dict(geometry=g,platform=p,setting=m,contrast=c,metric=k,**stats))
    for (p,c,k),sub in e.groupby(['platform','contrast','metric']):
        v = sub.pivot(index='seed',columns=['geometry','setting'],values='value')
        ref = v['cylinder','point']
        if part=='geometry':
            alt = v['sphere','point']
            add('cylinder',p,'point',c,k,ref)
            add('sphere',p,'point',c,k,alt)
            add('sphere_minus_cylinder',p,'point',c,k,alt-ref)
        else:
            alt = v['cylinder','execution']
            add('cylinder',p,'paired_point',c,k,ref.loc[alt.dropna().index])
            add('cylinder',p,'execution',c,k,alt)
            add('cylinder',p,'execution_minus_point',c,k,alt-ref)
    return pd.DataFrame(out)


def completions(m):
    # C/E and D/F are different clip replays on the same executions.
    d = m[(m.setting=='execution') & m.condition.isin(list('ABCD'))].copy()
    if not (d.steps.eq(B*H*PASSES)==d.status.eq('complete')).all():
        raise ValueError('Execution status does not match measured arrivals')
    rows = []
    for (p,c),sub in d.groupby(['platform','condition']):
        done = sub[sub.status=='complete']
        rows.append(dict(platform=p,route=c,attempts=len(sub),complete=len(done),
            blocked=sum(sub.status=='blocked'),timeout=sum(sub.status=='timeout'),
            **done[['seconds','wait_robot_s','alternates','ik_rejected','conflicts']].mean().to_dict()))
    return pd.DataFrame(rows)


def planar(dest):
    d = pd.read_csv(dest/'planar.csv')
    expected = {(s,i) for s in seeds('planar') for i in (0,1)}
    if (set(zip(d.seed,d.yielding))!=expected or len(d)!=len(expected)
            or not (d.steps.eq(B*H*PASSES)==d.status.eq('complete')).all()):
        raise ValueError('Planar rollout grid')
    failed = d[d.status=='initial_timeout']
    if len(failed) and (not failed.groupby('seed').size().eq(2).all() or not failed.steps.eq(0).all()):
        raise ValueError('Unpaired start failure')
    for seed in seeds('planar'):
        if seed in set(failed.seed):
            continue
        with np.load(dest/f'planar-{seed}-0.npz') as a, np.load(dest/f'planar-{seed}-1.npz') as b:
            end = int(b['detours'][0,0])+1 if len(b['detours']) else len(b['poses'])
            np.testing.assert_array_equal(a['poses'][:end],b['poses'][:end])
    for r in d.itertuples():
        if r.status=='initial_timeout':
            continue
        with np.load(dest/f'planar-{r.seed}-{r.yielding}.npz',allow_pickle=False) as z:
            pos,events = z['poses'],z['events']
            if not np.isfinite(pos).all() or len(events)!=r.steps:
                raise ValueError('Invalid Robotarium log')
            ti,i,k,x,y,s,dz = events[:,:7].astype(int).T
            goals = np.stack(((x+s-18)*.325*2*np.pi/36,-.65+(y+dz)*.065),axis=1)
            np.testing.assert_allclose(np.linalg.norm(pos[ti,i,:2]-goals,axis=1),events[:,-1],atol=1e-9)
            if events[:,-1].max()>.009 or any(not np.array_equal(k[i==j],np.arange((i==j).sum())) for j in range(B)):
                raise ValueError('Non-sequential events or missed waypoint')
            a,b = np.triu_indices(B,1)
            dist = np.linalg.norm(pos[:,a,:2]-pos[:,b,:2],axis=-1)
            np.testing.assert_allclose(dist.min(),r.min_sep_m,atol=1e-10)
    result = []
    for mode,g in d.groupby('yielding'):
        done = g[g.status=='complete']
        result.append(dict(yielding=mode,attempts=len(g),initial_timeout=sum(g.status=='initial_timeout'),
                           complete=len(done),blocked=sum(g.status=='blocked'),
                           timeout=sum(g.status=='timeout'),mean_steps=g.steps.mean(),
                           complete_seconds=done.seconds.mean(),min_sep_m=g.min_sep_m.min(),
                           max_endpoint_m=g.max_endpoint_m.max(),detours=g.detours.mean(),
                           **g[['bounds','collisions','actuators']].sum().to_dict()))
    v = d.assign(ok=d.status.eq('complete').astype(int)).pivot(index='seed',columns='yielding',values='ok')
    return pd.DataFrame(result),dict(both=int((v.sum(axis=1)==2).sum()),neither=int((v.sum(axis=1)==0).sum()),
        gained=int(((v[1]-v[0])==1).sum()),lost=int(((v[1]-v[0])==-1).sum()))


def check(dest):
    tables = {}
    audit = {}
    for part in ('geometry','motion'):
        raw,valid = scores(dest,part)
        audit[part] = dict(seeds=len(seeds(part)),field_rows=len(raw),complete_fields=int((raw.status=='complete').sum()))
        tables[part+'_effects'] = estimates(part,valid)
        tables[part+'_means'] = valid.groupby(GROUP+['condition'])[METRICS].mean().reset_index()
        tables[part+'_means']['n'] = valid.groupby(GROUP+['condition']).size().to_numpy()
        if part=='geometry':
            tables['material'] = raw.groupby(['geometry','condition'],as_index=False)[
                ['length','clips_per_length','crossings','core_pct']].mean()
        else:
            tables['completion'] = completions(raw)
            audit['tracks'] = verify(dest,raw)
    (dest/'scene.json').write_text(json.dumps(example(dest),separators=(',',':'))+'\n')
    tables['planar_summary'],audit['planar_pairs'] = planar(dest)
    tables['approach_summary'],audit['approach_pairs'] = planar(dest/'approach')
    for name,t in tables.items():
        t.to_csv(dest/(name+'.csv'),index=False,float_format='%.10g')
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path)
    check(ap.parse_args().dest)
