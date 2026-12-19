"""Re-score the same builds on alternate targets without changing the policies or the panel."""
from pathlib import Path

import numpy as np
import pandas as pd

from .density import release
from .geometry import on_mold
from .metrics import DEFAULT, amplitude
from .quadrature import score
from .policy import LinearWeights
from .prediction import route, join
from .prediction import Policy, predict_route, predict_join
from .protocol import block
from .report import swaps, INDEX
from .study import DESIGNS, CELLS, FINE, PLATFORMS, KEYS, batch, complete, save

ARMS = ['A3','B3','C3','PR','PJ','PR+PJ']
IDENTITY = [*INDEX,'condition']


def replay(job):
    seed,w,pr,pj = job
    rows = []
    for b,k in CELLS:
        for arm,predicted in [('A',False),('B',False),('C',False),('C',True)]:
            h = route(seed,b,k,arm,w,decide=predict_route(pr) if predicted else None)
            mold = on_mold(h,'cylinder')
            for with_pj in ([False,True] if arm=='C' else [False]):
                name = ('PR+PJ' if predicted else 'PJ') if with_pj else ('PR' if predicted else arm+'3')
                audit = []
                ids = join(h,k,arm,w,decide=predict_join(pj) if with_pj else None,audit=audit)
                mat = release(h,mold,ids)
                xy = mat.sections(DEFAULT.h)
                d = dict(seed=seed,platform=b,target=k,condition=name,joints=len(ids),
                         contacts=len(audit),a1=amplitude(xy,DEFAULT.h,1),a2=amplitude(xy,DEFAULT.h,2))
                if audit:
                    vals = np.asarray(audit)[:,2:5]
                    d.update(local_density=vals[:,0].mean(),local_demand=vals[:,1].mean(),
                             local_score=vals[:,2].mean())
                for metric,grid in [('sw',DEFAULT),('fine',FINE)]:
                    costs = score(mat,DESIGNS,grid)
                    d[metric] = costs[k]
                    d.update({metric+'_'+x:costs[x] for x in KEYS})
                rows.append(d)
    return rows


def summarize(frame,scores,seeds):
    complete(frame,dict(seed=seeds,platform=PLATFORMS,target=KEYS,condition=ARMS))
    ref = scores[scores.condition.isin(ARMS)].set_index(IDENTITY).sort_index()
    replayed = frame.set_index(IDENTITY).sort_index()
    if not ref.index.equals(replayed.index):
        raise ValueError('Response panel differs from the main panel')
    tables = []
    for metric in ['sw','fine']:
        if not np.allclose(ref[metric],replayed[metric],atol=3e-12,rtol=0):
            raise ValueError('Released scores changed on replay')
        values = frame.rename(columns={metric+'_'+x:'cost_'+x for x in KEYS}).copy()
        values['sw'] = frame[metric]
        tables.append(swaps(values,metric))
    cols = ['a1','a2','contacts','joints','local_density','local_demand','local_score']
    cells = frame.groupby(['platform','target','condition'],as_index=False)[cols].mean()
    return pd.concat(tables,ignore_index=True),cells


def run(root,config,selected,workers):
    root = Path(root)
    seeds = block(config,'test')
    w = LinearWeights(**config['weights'])
    pr,pj = [Policy(**selected['models'][k]) for k in ['PR','PJ']]
    jobs = [(s,w,pr,pj) for s in seeds]
    frame = pd.DataFrame([r for group in batch(replay,jobs,workers) for r in group])
    save(root,'response_replay',frame)
