"""Select one nonzero reactive gain across both platforms. Zero is the pressure-only reference."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from .model import PLATFORMS, TARGETS, simulate, performance

DEV = range(201000,201096)
GAINS = (0., .05, .10, .20, .40, .80)


def one(seed):
    out = []
    for platform in PLATFORMS:
        # The angle-uniform contrast is zero at every cell.
        u = simulate(seed,platform,'C',TARGETS[0],gain=0.)[2]
        for gain in GAINS:
            fields = [u]+[simulate(seed,platform,'C',name,gain=gain)[2] for name in TARGETS[1:]]
            out.append(dict(seed=seed,platform=platform,gain=gain,**performance(fields)))
    return out


def develop(dest, workers):
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        df = pd.DataFrame(row for rows in pool.map(one,DEV,chunksize=2) for row in rows)
    df.to_csv(dest/'development.csv',index=False,float_format='%.10f')
    means = df.groupby(['gain','platform'])[['tv','swap',*TARGETS]].mean()
    means.to_csv(dest/'development_means.csv',float_format='%.8f')
    print(means.round(4).to_string())
    result = df.groupby('gain').tv.mean()
    print('Pooled TV across platforms\n',result)
    return float(result.drop(0.).idxmin())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest')
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    print('Selected nonzero gain',develop(args.dest,args.workers))
