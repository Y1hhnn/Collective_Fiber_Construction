"""Generate the 4/6/8/12-pass density comparison using seeds 160000 to 160499.

For each target, distinguish the mean of 500 individual errors from error of the
mean field. Store exactly one illustrative geometry, the first seed, as knots
between which released fiber spans are straight.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .geometry import R, settle
from .joining_rate import candidates, walk, on_mold, evaluate, targets, PASSES, TARGETS
from .joining_pass_check import NEW

RATE = .3


def knots(h, m, ids):
    xyz = settle(m[:,[0,-1]],h.contacts,ids)/R
    keep = np.zeros(xyz.shape[:2],bool)
    keep[:,[0,-1]] = True
    clips = []
    for i in ids:
        c=h.contacts[i]
        keep[c.i,c.a]=keep[c.j,c.b]=True
        clips.append([c.i,c.a])
        np.testing.assert_allclose(xyz[c.i,c.a],xyz[c.j,c.b],atol=1e-9)
    paths=[list(zip(np.where(a)[0].tolist(),np.round(x[a],5).tolist()))
           for a,x in zip(keep,xyz)]
    return dict(paths=paths,clips=clips)


def collect(args):
    seed,p = args
    data = {}
    for mode in ('M','Base'):
        h=walk(seed,'periodic',mode,passes=p)
        m=on_mold(h,'cylinder')
        rules=candidates(h,RATE) if mode=='M' else {'Base':[[]]*3}
        cache={}
        for key,sets in rules.items():
            if key=='Random50':
                continue
            d=dict(items=[],rows=[])
            for j,ids in enumerate(sets):
                idx=tuple(ids)
                if idx not in cache:
                    cache[idx]=evaluate(h,m,ids)
                vals,share=cache[idx]
                if seed==NEW and (j==0 or key=='Target'):
                    d['items'].append(knots(h,m,ids))
                d['rows'].append([*share.ravel(),vals[3+j],len(ids)])
            data[key]=d
    return p,data


def pack(values):
    return [[s[:32].reshape(2,4,4).round(8).tolist(),round(float(s[32]),5),
             round(float(s[33]),4)] for s in values]


def main(dest,workers):
    check=pd.read_csv(dest/'pass_check.csv')
    seeds=check.seed.tolist()
    assert seeds==list(range(NEW,NEW+len(seeds)))
    vis=dict(target=targets().tolist(),runs={},seed=NEW,n=len(seeds))
    sums={}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs=[(s,p) for s in seeds for p in PASSES]
        for p,res in ex.map(collect,jobs,chunksize=4):
            if p not in vis['runs']:
                vis['runs'][p]={k:dict(items=d['items'],example=pack(np.array(d['rows'])))
                                for k,d in res.items()}
            for k,d in res.items():
                sums[p,k]=sums.get((p,k),0)+np.array(d['rows'])
    rows=[]
    for (p,k),total in sums.items():
        a=total/len(seeds)
        np.testing.assert_allclose(a[:,:32].sum(axis=1),1.)
        if p in (8,12):
            name={'Base':'Base'+str(p),'Random':f'fixed{p}_blind',
                  'Target':f'fixed{p}_tv'}.get(k,k+str(p))
            np.testing.assert_allclose(a[:,32].mean(),check[name].mean(),rtol=0,atol=1e-9)
        vis['runs'][p][k]['stats']=pack(a)
        rows.append([p,k,a[:,33].mean(),*a[:,32],a[:,32].mean()])
    df=pd.DataFrame(rows,columns=['passes','policy','mean_clips',*TARGETS,'mean_tv'])
    df.to_csv(dest/'illustrated_means.csv',index=False,float_format='%.7f')
    (dest/'illustrated.json').write_text(json.dumps(vis,separators=(',',':'))+'\n')
    print(df.round(3).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    main(args.dest,args.workers)
