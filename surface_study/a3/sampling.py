"""A3 partitions are subsets of the ranges reserved before A1."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..a1.validate import protocol
from .trials import batch, N_PJ

FEATURES = [f'x{i}' for i in range(30)]
SPLITS = ('train','select','validate')


def config():
    cfg = protocol()
    a,b = cfg['seed_ranges_inclusive']['a3_train']
    c,d = cfg['seed_ranges_inclusive']['a3_tune']
    mid = (c+d+1)//2
    return dict(study='A3-cylinder-v1',parent=cfg['id'],target_sha256=cfg['target_sha256'],
                train=[a,b],select=[c,mid-1],validate=[mid,d],gain=cfg['rr_gain'],
                pr_draws=1,pj_draws=N_PJ,features=len(FEATURES),
                ridge_penalties=[.001,.01,.1,1.,10.],
                threshold_quantiles=[0.,.5,.9,.98,.995],
                directional_cutoff_pp={'PR':.05,'PJ':.01},random_k_draws=4)


def seeds(split):
    if split not in SPLITS:
        raise ValueError('Only A3 partitions are allowed')
    start,end = config()[split]
    return range(start,end+1)


def generate(dest,workers):
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    cfg = config()
    (dest/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    with ProcessPoolExecutor(workers) as pool:
        for split in SPLITS:
            ids = seeds(split)
            tmp = dest/(split+'.part')
            with tmp.open('w',newline='') as f:
                for i,rows in enumerate(pool.map(batch,((s,cfg['gain']) for s in ids),chunksize=5),1):
                    if i==1:
                        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
                        writer.writeheader()
                    writer.writerows(rows)
                    if i%250==0:
                        print(f'{split} {i}/{len(ids)}',flush=True)
            tmp.replace(dest/(split+'.csv'))
