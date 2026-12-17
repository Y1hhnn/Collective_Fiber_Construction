"""Exploratory pilot. See README for units, limitations and rerun instructions."""
from itertools import combinations_with_replacement
import random, csv, argparse, json
from pathlib import Path
import numpy as np
from .geometry import (family, PRIMARY, GEOM, B, H, K, R, L, WIDTH, RS, on_mold, walk,
                       hybrid_ids, settle, thickness, segments, sheet, surface, panel)
from .measure import Sensor
SCENES=PRIMARY+('meridians',)
TRAIN=range(150000,150160)
TEST=range(152000,152120)
LABEL_N=96
EVAL_N=160
DRAWS=16
TYPES=('uniform','diagonal','checker')
j,i=np.mgrid[:4,:4]
patterns=np.stack((np.zeros(16),np.where((i-j)%4<2,1.,-1.).ravel(),np.where((i+j)%2==0,1.,-1.).ravel()))

def targets(mean=.15):
    return (1+patterns/3)*mean

def error(field,sensor,mean=.15):
    return 100*np.sum(sensor.areas*np.abs(field-targets(mean)),axis=1)

def features(h,g):
    """Information available on current crossing. No access to later endpoints."""
    rows=[]
    for c in h.contacts:
        w=36 if g=='cylinder' else H
        page=panel(c.i,family(g))
        u,v=(c.u+.5)/w,(c.v+.5)/H
        su,sv=h.uv[c.i,0]/[w,H]
        if g=='meridians':
            a=2*np.pi*(page+v)/4
            b=2*np.pi*page/4
            inp=[np.cos(a),np.sin(a),np.cos(b),np.sin(b),2*u-1,2*su-1]
        elif g=='cylinder':
            a=2*np.pi*u
            b=2*np.pi*su
            inp=[np.cos(a),np.sin(a),np.cos(b),np.sin(b),2*v-1,2*sv-1]
        else:
            inp=[2*u-1,2*v-1,2*su-1,2*sv-1,float(page),float(c.i%B<2)]
        z=c.a/K
        raw=[*inp,c.slope,min(3,c.count-1)/3.,c.i//B/3.,z,abs(2*z-1)]
        rows.append([1.,*raw,*(a*b for a,b in combinations_with_replacement(raw,2))])
    return np.asarray(rows,dtype=float).reshape(-1,78)

def solution(h,m,ids):
    xyz=settle(m[:,[0,-1]],h.contacts,ids)
    return xyz,segments(h,xyz,ids)

def train(g):
    sensor=Sensor(g,LABEL_N)
    feats,labels,base=[],[],[]
    for seed in TRAIN:
        for mode in ('M','Base'):
            h=walk(seed,family(g),mode)
            m=on_mold(h,g)
            rng=random.Random(2*seed+int(mode=='M'))
            options=range(len(h.contacts))
            f=features(h,g)
            if mode=='M':
                for ids in ([],hybrid_ids(h)):
                    base.append(np.sum(sensor.areas*sensor(solution(h,m,ids)[1])))
            for k in rng.sample(options,min(8,len(options))):
                p=rng.uniform(.05,.85)
                skip=[q for q in options if q!=k and rng.random()<p]
                feats.append(f[k])
                labels.append(error(sensor(solution(h,m,skip)[1]),sensor)-
                              error(sensor(solution(h,m,skip+[k])[1]),sensor))
    X,Y=np.asarray(feats),np.asarray(labels)
    penalty=np.eye(X.shape[1])*20.
    penalty[0,0]=0
    weights=np.linalg.solve(np.einsum('ni,nj->ij',X,X)+penalty,np.einsum('ni,nj->ij',X,Y))
    return dict(weights=weights.tolist(),n=len(X),mean=float(np.mean(base)))

def save(folder,name,records):
    with (folder/(name+'.csv')).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def stats(h,m,ids,sensor,mean):
    xyz,segs=solution(h,m,ids)
    field=sensor(segs)
    return np.array([100*np.sum(sensor.areas*field),100*thickness(xyz),
                     100*np.sum(sensor.areas*(field<.01)),*error(field,sensor),*error(field,sensor,mean)])

def evaluate(g,model,folder):
    s=Sensor(g,EVAL_N)
    views={'quarter':Sensor(g,EVAL_N,R/4),'threeq':Sensor(g,EVAL_N,R*.75),
           'fine':Sensor(g,320),'finer':Sensor(g,640)}
    result,ablation,fields=[],[],[]
    mean=model.get('mean',.15)
    for seed in TEST:
        for route in (('M','Base','MaskOld') if g in SCENES else ('M',)):
            h=walk(seed,family(g),route)
            m=on_mold(h,g)
            count=len(h.contacts)
            shared=dict(g=g,seed=seed,route=route,contacts=count,
                        length=float(np.linalg.norm(np.diff(m,axis=1),axis=2).sum()))
            def record(policy,ids,value):
                result.append(dict(**shared,policy=policy,clips=len(ids),**dict(zip(
                    ('cover','rms','sparse','uniform','diagonal','checker','cal_uniform','cal_diagonal','cal_checker'),value))))
            hy=hybrid_ids(h)
            group={'hybrid':hy}
            if route=='M':
                group.update(none=[],all=list(range(count)))
                if g in SCENES:
                    pred=np.einsum('ij,jk->ik',features(h,g),model['weights'])
                    group.update({'pj_'+t:np.flatnonzero(pred[:,idx]>0).tolist() for idx,t in enumerate(TYPES)})
            for policy,ids in group.items():
                record(policy,ids,stats(h,m,ids,s,mean))
                if route=='M' and policy.startswith('pj_'):
                    rng=random.Random(814730+seed)
                    vals=[stats(h,m,rng.sample(range(count),len(ids)),s,mean) for _ in range(DRAWS)]
                    record(policy.replace('pj_','rk_'),ids,np.mean(vals,axis=0))
                if route=='M' and policy in ('none','hybrid','pj_diagonal','all'):
                    xyz,segs=solution(h,m,ids)
                    field=s(segs)
                    fields.append(dict(g=g,seed=seed,policy=policy,**{'c%02d'%k:v for k,v in enumerate(field)}))
                    for key,view in views.items():
                        if key in ('fine','finer') and seed>=TEST.start+20:
                            continue
                        a=view(segs)
                        ablation.append(dict(g=g,seed=seed,policy=policy,view=key,
                             cover=100*np.sum(view.areas*a),diagonal=error(a,view)[1],
                             base_cover=100*np.sum(s.areas*field),base_diagonal=error(field,s)[1]))
    save(folder,g,result)
    save(folder,g+'_sensitivity',ablation)
    save(folder,g+'_fields',fields)
    return result

def run(folder,geometries):
    folder.mkdir(exist_ok=True,parents=True)
    for g in geometries:
        print('training',g,flush=True)
        model=train(g) if g in SCENES else {}
        if model:
            (folder/(g+'.json')).write_text(json.dumps(model,separators=(',',':')))
        print('testing',g,model.get('mean'),flush=True)
        evaluate(g,model,folder)
        print('finished',g,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--geometry',nargs='+',default=GEOM+('meridians',),choices=GEOM+('meridians',))
    args=parser.parse_args()
    run(args.out,args.geometry)
