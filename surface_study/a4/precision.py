"""Planning sensitivity from A2/A3 development data only. Never reads A4 outcomes."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import nct,t
from pathlib import Path

from .estimands import study_i,study_ii
from ..a1.validate import protocol


def planning(a2,a3):
    ranges = protocol()['seed_ranges_inclusive']
    start,end = ranges['a4_test']
    n = end-start+1
    critical = t.ppf(1-.05/8,n-1)
    def power(d):
        return nct.sf(critical,n-1,d)+nct.cdf(-critical,n-1,d)
    shift = brentq(lambda d:power(d)-.8,0.,20.)
    rows = []
    for d,key in ((study_i(a2),'a2_development'),(study_ii(a3),'a3_tune')):
        lo,hi = ranges[key]
        if key=='a3_tune':
            lo = (lo+hi+1)//2
        for question,f in d['fixed'].items():
            pooled = (f+d['mobile'][question])/2
            if set(pooled.index)!=set(range(lo,hi+1)) or not np.isfinite(pooled).all():
                raise ValueError('Unexpected development data')
            sd = pooled.std(ddof=1)
            rows.append(dict(contrast=question,development_n=len(pooled),development_sd=sd,
                             planned_n=n,minimum_detectable_pp=shift*sd/np.sqrt(n)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='Directory containing a2/scores.csv and a3/closed.csv')
    args = parser.parse_args()
    print(planning(pd.read_csv(args.root/'a2/scores.csv'),pd.read_csv(args.root/'a3/closed.csv'))
          .to_csv(index=False,float_format='%.8f'),end='')
