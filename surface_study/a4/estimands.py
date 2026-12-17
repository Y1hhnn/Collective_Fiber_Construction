"""Pre-specified A4 contrasts. Each entry of each vector is one paired seed."""
import numpy as np
import pandas as pd
from scipy.stats import t

PLATFORMS = ('fixed','mobile')
QUESTIONS = ('RQ1A','RQ1B','RQ2','RQ3')


def study_i(table):
    wide = table[table.rule.isin(['random','none'])].pivot(
        index='seed',columns=['platform','passes','rule','mode'],values='tv')
    out = {}
    for p in PLATFORMS:
        def diff(n,rule='random'):
            return wide[p,n,rule,'M'] - wide[p,n,rule,'MaskOld']
        out[p] = {'RQ1A':diff(12)-diff(4), 'RQ1B':diff(12)-diff(12,'none')}
    return out


def study_ii(table,metric='tv'):
    w = table.pivot(index='seed',columns=['platform','condition'],values=metric)
    return {p:{'RQ2':w[p,'D']-w[p,'C'], 'RQ3':w[p,'E']-w[p,'C']} for p in PLATFORMS}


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


def contrasts(one,two):
    a,b = study_i(one),study_ii(two)
    diag,check,swap = [study_ii(two,k) for k in ('diagonal','checkerboard','swap')]
    rows = []
    def record(family,contrast,platform,x):
        rows.append(dict(family=family,contrast=contrast,platform=platform,**estimate(x)))
    def strata(f,m):
        if not f.index.equals(m.index):
            raise ValueError('Unpaired platforms')
        return {'average':(f+m)/2,'fixed':f,'mobile':m,'mobile_minus_fixed':m-f}
    for q in QUESTIONS:
        v = a if q in a['fixed'] else b
        for p,x in strata(v['fixed'][q],v['mobile'][q]).items():
            family = {'average':'primary_tv','mobile_minus_fixed':'rq4'}.get(p,'platform_tv')
            record(family,q,p,x)
        if q in b['fixed']:
            pattern = [diag[p][q]-check[p][q] for p in PLATFORMS]
            for p,x in strata(*pattern).items():
                record('rq4',q+'_diagonal_minus_checkerboard',p,x)
            for p,x in strata(swap['fixed'][q],swap['mobile'][q]).items():
                record('swap',q,p,x)
    for p in PLATFORMS:
        w = two[two.platform==p].pivot(index='seed',columns='condition',values='tv')
        record('controls_tv','F-C',p,w.F-w.C)
        record('controls_tv','PR_x_PJ',p,(w.F-w.E)-(w.D-w.C))
        record('controls_tv','E-RandomK',p,w.E-w.RandomK)
        record('controls_tv','F-PR_RandomK',p,w.F-w.PR_RandomK)
    df = pd.DataFrame(rows)
    expected = dict(primary_tv=4,platform_tv=8,rq4=12,swap=8,controls_tv=8)
    if df.groupby('family').size().to_dict()!=expected or df.n.nunique()!=1:
        raise ValueError('Incomplete multiplicity family or seed block')
    df['p_holm'] = df.groupby('family').p.transform(holm)
    df['reject_05'] = df.p_holm<=.05
    return df
