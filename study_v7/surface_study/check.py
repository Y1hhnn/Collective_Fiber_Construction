"""Independent follow-up on a single design after the exploratory geometry screen."""
from pathlib import Path
import argparse, json, random
import numpy as np
from .pilot import (SCENES, features, save, solution, Sensor, error, TEST, TRAIN,
                    walk, family, on_mold, hybrid_ids, R, DRAWS)
from .geometry import thickness, WIDTH
HOLDOUT=range(153000,153320)
RES=192
DEPTHS=(.25,.5,.75)
def experiment(folder,g):
    model=json.loads((folder/(g+'.json')).read_text())
    sensors=[Sensor(g,RES,d*R) for d in DEPTHS]
    rows=[]
    for seed in HOLDOUT:
        for mode in ('M','MaskOld','Base'):
            h=walk(seed,family(g),mode)
            m=on_mold(h,g)
            length=float(np.linalg.norm(np.diff(m,axis=1),axis=2).sum())
            def score(ids):
                xyz,lines=solution(h,m,ids)
                a=sensors[1]
                y=a(lines)
                # Footprint rescaling is only a sensitivity check, not actual length control.
                w=WIDTH*(16*24*2*R*np.sqrt(4*np.sin(np.pi/72)**2+.1**2))/length
                equal=np.bincount(a.ids,a.w*a.hits(lines,w))/a.areas
                return np.array([100*np.sum(a.areas*y),100*thickness(xyz),
                     100*np.sum(a.areas*(y<.01)),error(y,a)[1],error(equal,a)[1],
                     error(sensors[0](lines),sensors[0])[1],error(sensors[2](lines),sensors[2])[1]])
            def record(policy,k,vals):
                rows.append(dict(g=g,seed=seed,route=mode,policy=policy,length=length,
                    contacts=len(h.contacts),clips=k,**dict(zip(
                    ('coverage','rms','sparse','diagonal','area_proxy','quarter','threeq'),vals))))
            hy=hybrid_ids(h)
            record('hybrid',len(hy),score(hy))
            if mode=='Base': continue
            record('none',0,score([]))
            if mode!='M': continue
            y=np.einsum('ij,j->i',features(h,g),np.asarray(model['weights'])[:,1])
            pj=np.flatnonzero(y>0).tolist()
            record('pj',len(pj),score(pj))
            rng=random.Random(19309+seed)
            # All metrics are averaged within a run, including the sensitivity checks.
            rk=[score(rng.sample(range(len(y)),len(pj))) for _ in range(DRAWS)]
            record('random',len(pj),np.mean(rk,axis=0))
    save(folder,g+'_check',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('geometry',nargs='*')
    args=p.parse_args()
    assert not set(HOLDOUT)&(set(TEST)|set(TRAIN))
    for g in args.geometry or SCENES:
        print('check',g,flush=True)
        experiment(args.folder,g)
