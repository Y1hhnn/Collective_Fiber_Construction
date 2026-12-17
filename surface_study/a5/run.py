"""Generate raw A5 paired fields for geometry or execution. Store trajectories locally."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from .common import seeds
from .experiments import suite,design


def batch(args):
    seed,part,dest = args
    rows,shares = [],[]
    for shape,platform,setting in layouts(part):
        engine = None
        if setting=='execution':
            from .motion import Motion
            engine = lambda: Motion(platform,dest/'ur5')
        records,masses,tracks = suite(seed,shape,platform,engine)
        rows.extend(dict(setting=setting,**row) for row in records)
        shares.append(masses)
        if tracks:
            np.savez_compressed(dest/f'{platform}-{seed}.npz',**tracks)
    return rows,np.concatenate(shares)


def layouts(part):
    if part=='geometry':
        return [(g,'mobile','point') for g in ('cylinder','sphere')]
    return [('cylinder',p,m) for p in ('fixed','mobile') for m in ('point','execution')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part',choices=['geometry','motion'])
    parser.add_argument('dest',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    a = parser.parse_args()
    a.dest.mkdir(parents=True,exist_ok=True)
    design('sphere')
    rows,fields = [],[]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = pool.map(batch,[(s,a.part,a.dest) for s in seeds(a.part)])
        for i,(values,m) in enumerate(jobs,1):
            rows.extend(values)
            fields.append(m)
            if i%10==0:
                print(a.part,i,flush=True)
    np.save(a.dest/(a.part+'.npy'),np.concatenate(fields))
    pd.DataFrame(rows).to_csv(a.dest/(a.part+'.csv'),index=False)


if __name__=='__main__':
    main()
