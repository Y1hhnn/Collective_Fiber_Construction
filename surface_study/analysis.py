"""Paired inference and within-seed action summaries."""
import numpy as np
from scipy.stats import t


def holm(p):
    p = np.asarray(p,float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid family of p values')
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj


def estimate(x):
    a = np.asarray(x,float)
    if a.ndim!=1 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError('Incomplete or nonfinite pairs')
    n,m,sd = len(a),a.mean(),a.std(ddof=1)
    se = sd/np.sqrt(n)
    half = t.ppf(.975,n-1)*se
    p = 2*t.sf(abs(m/se),n-1) if se else float(m==0.)
    return dict(n=n,mean=m,lo=m-half,hi=m+half,sd=sd,p=p)


def activity(events):
    """Average per-build clip fractions. Empty paths have no defined clip rate."""
    trials = events.copy()
    eligible = trials.crossings > 0
    trials['rate'] = trials.joints / trials.crossings.where(eligible)
    trials['none'] = (trials.joints == 0).where(eligible).astype(float)
    trials['all'] = (trials.joints == trials.crossings).where(eligible).astype(float)
    keys = ['platform', 'condition', 'target']
    # Average multiple offline draws before weighting seeds equally.
    builds = trials.groupby(keys + ['seed'])[['crossings','joints','rate','none','all']].mean()
    summary = builds.groupby(level=keys)
    table = summary.mean()
    table['n'] = summary.size()
    table['n_with_crossings'] = summary.rate.count()
    return table
