"""Independent confirmation after the 157000 screen. No refitting in this script.

Use 8 passes as the primary setting. Paired contrasts lock the routing and the
candidate set except for explicitly named route and pass-count comparisons.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import t

from .joining_validation import (PASSES, TARGETS, discrimination, evaluate, fixed_rules,
                                 gate, on_mold, walk)

START = 158000
DRAWS = 8
CONTROL = ('NoJoin','Random50','Random10','Hybrid','Spacing')


def confirm(args):
    seed, p = args
    h = walk(seed,'periodic','M',passes=p)
    m = on_mold(h,'cylinder')
    rules = fixed_rules(h)
    rng = random.Random(seed+7100000)
    scores = {}
    row = dict(seed=seed,passes=p,contacts=len(h.contacts))
    def get(ids):
        key = tuple(sorted(ids))
        if key not in scores:
            scores[key] = evaluate(h,m,key)
        return scores[key]
    def matched(k):
        samples = [get(rng.sample(range(len(h.contacts)),k))[0] for _ in range(DRAWS)]
        return np.mean(samples,axis=0)
    for key in CONTROL:
        r = get(rules[key])[0]
        row[key] = r[3:].mean()
        row[key+'_clips'] = r[0]
        if key=='Spacing':
            row['empty_pct'],row['inner_pct'] = r[1:3]
            for j,target in enumerate(TARGETS):
                row[key+'_'+target] = r[3+j]
    row['RandomK_Spacing'] = matched(len(rules['Spacing']))[3:].mean()
    out = [get(gate(h,j,1)) for j in range(3)]
    errors = np.stack([r[0][3:] for r in out])
    metrics = discrimination([v[1] for v in out],errors)
    for name,value in zip(('InnerGate','output_distance','swap','recognition',*TARGETS),metrics):
        row[name] = value
    for j in (1,2):
        k = int(out[j][0][0])
        row['clips_'+TARGETS[j]] = k
        row['RandomK_'+TARGETS[j]] = matched(k)[3+j]
    for route,rule in [('Base','NoJoin'),('MaskOld','Spacing'),('Base','Spacing'),('MaskOld','NoJoin')]:
        g = walk(seed,'periodic',route,passes=p)
        r = evaluate(g,on_mold(g,'cylinder'),fixed_rules(g)[rule])[0]
        row[route+'_'+rule] = r[3:].mean()
    return row


def summary(df,dest):
    if df.duplicated(['seed','passes']).any() or df.isna().any().any():
        raise ValueError('Invalid pairing')
    table = df.set_index(['passes','seed']).sort_index()
    means = df.drop(columns='seed').groupby('passes').mean()
    means.to_csv(dest/'means.csv',float_format='%.7f')
    def v(p,key):
        return table.loc[p,key]
    a = table.loc[8]
    tests = {}
    for key in ['NoJoin','Hybrid','Random50','RandomK_Spacing','Base_NoJoin']:
        tests['8 Spacing minus '+key] = a.Spacing-a[key]
    for key in TARGETS[1:]:
        tests['8 InnerGate minus RandomK '+key] = a[key]-a['RandomK_'+key]
    for i,j in [(8,4),(12,8)]:
        for key in ('Spacing','swap','recognition','checkerboard','diagonal','empty_pct'):
            tests[f'{i} minus {j} '+key] = v(i,key)-v(j,key)
    for p in PASSES:
        tests[str(p)+' swap'] = v(p,'swap')
    results = []
    for name,diff in tests.items():
        n = len(diff)
        if n!=df.seed.nunique() or diff.isna().any():
            raise ValueError('Unpaired subjects')
        m,s = diff.mean(),diff.sem()
        e = s*t.ppf(.975,n-1)
        b = s*t.ppf(1-.025/len(tests),n-1)
        results.append(dict(contrast=name,n=n,diff=m,lo=m-e,hi=m+e,
                            simultaneous_lo=m-b,simultaneous_hi=m+b))
    pd.DataFrame(results).to_csv(dest/'contrasts.csv',index=False,float_format='%.7f')
    print(means.T.round(3).to_string())
    print(pd.DataFrame(results).round(3).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--n',type=int,default=500)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    args = [(s,n) for s in range(START,START+a.n) for n in PASSES]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,r in enumerate(ex.map(confirm,args,chunksize=4)):
            rows.append(r)
            if (i+1)%400==0:
                print(i+1,'/',len(args),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.dest/'confirmation.csv',index=False)
    summary(df,a.dest)
