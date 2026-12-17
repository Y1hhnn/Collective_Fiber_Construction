"""Choose a target-blind Bernoulli baseline on the screen, then lock its rate.

Confirm on new seeds (159000+). Use identical per-contact random numbers for
the blind rule and a simple local design-aware comparator. No online knowledge
of future events. A RandomK draw is a separate offline control only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import numpy as np
import pandas as pd
from scipy.stats import t
from .joining_validation import (START, PASSES, TARGETS, targets, walk, on_mold, evaluate,
                                 fixed_rules, discrimination, H)
from .joining_confirmation import DRAWS

HOLDOUT = 159000
RATES = tuple(j/10 for j in range(11))


def coins(h):
    rng = random.Random(h.seed+2300000)
    return np.array([rng.random() for _ in h.contacts])


def select(h, p, target=None):
    """Use the on-mold crossing's azimuth and height. No predicted geometry."""
    threshold = p
    if target is not None:
        d = targets()[target,0]-targets()[0,0]
        sign = np.array([np.sign(d[c.u//9,c.v//(H//4)]) for c in h.contacts])
        threshold = p+min(p,1-p)*sign
    return np.flatnonzero(coins(h) < threshold).tolist()


def tune(args):
    seed, mode, passes = args
    h = walk(seed,'periodic',mode,passes=passes)
    mold = on_mold(h,'cylinder')
    return [[seed,mode,p,*evaluate(h,mold,select(h,p))[0][3:]] for p in RATES]


def candidates(h,p):
    fixed = fixed_rules(h)
    adapted = [select(h,p,j) for j in range(3)]
    return {'Target':adapted, 'Random':[select(h,p)]*3,
            **{k:[fixed[k]]*3 for k in ('NoJoin','Spacing','Hybrid','Random50')}}


def locked(args):
    seed,passes,p = args
    h = walk(seed,'periodic','M',passes=passes)
    mold = on_mold(h,'cylinder')
    rng = random.Random(seed+9700000)
    cached = {}
    def get(ids):
        key = tuple(sorted(ids))
        if key not in cached:
            cached[key] = evaluate(h, mold, key)
        return cached[key]
    out = dict(seed=seed,passes=passes,p=p,contacts=len(h.contacts))
    fields = {}
    for rule,lists in candidates(h,p).items():
        items = [get(x) for x in lists]
        mat = np.stack([x[1] for x in items])
        err = np.stack([x[0][3:] for x in items])
        if rule=='Target':
            for name,val in zip(('tv','output_distance','swap','recognition',*TARGETS),discrimination(mat,err)):
                out[name]=val
            for j in [1,2]:
                k = len(lists[j])
                out['clips_'+TARGETS[j]] = k
                out['equalK_'+TARGETS[j]] = np.mean([
                    get(rng.sample(range(len(h.contacts)),k))[0][3+j] for _ in range(DRAWS)])
        else:
            out[rule] = err[0].mean()
            out[rule+'_clips'] = len(lists[0])
        out[rule+'_empty'] = np.mean([x[0][1] for x in items])
        fields[rule] = (mat,err.diagonal(),np.array(list(map(len,lists))))
    for mode,rule in [('Base','NoJoin'),('MaskOld','Random'),('Base','Random')]:
        g=walk(seed,'periodic',mode,passes=passes)
        y=[] if rule=='NoJoin' else select(g,p)
        metrics, mat = evaluate(g,on_mold(g,'cylinder'),y)
        out[mode+'_'+rule]=metrics[3:].mean()
        if rule=='NoJoin':
            fields['Base'] = (np.stack([mat]*3),metrics[3:],np.zeros(3))
    return out,fields


def analyze(df,dest):
    if df.duplicated(['seed','passes']).any() or df.isna().any().any():
        raise ValueError('Invalid pairs')
    means = df.drop(columns='seed').groupby('passes').mean()
    means.to_csv(dest/'locked_means.csv',float_format='%.7f')
    wide = df.set_index(['passes','seed']).sort_index()
    a = wide.loc[8]
    tests = {'8 Random minus '+other:a.Random-a[other] for other in
             ('NoJoin','Random50','Hybrid','Spacing','Base_NoJoin','MaskOld_Random')}
    tests['8 Target minus Random'] = a.tv-a.Random
    for key in TARGETS[1:]:
        tests['8 Target minus equalK '+key] = a[key]-a['equalK_'+key]
    for i,j in ((8,4),(12,8)):
        for key in ('swap','tv','recognition','diagonal','checkerboard','Random_empty'):
            tests[f'{i} minus {j} '+key] = wide.loc[i,key]-wide.loc[j,key]
    for p in PASSES:
        tests[f'{p} swap']=wide.loc[p,'swap']
    records=[]
    for key,d in tests.items():
        n=len(d)
        if n!=df.seed.nunique() or d.isna().any():
            raise ValueError('Missing pairs')
        e=t.ppf(.975,n-1)*d.sem()
        b=t.ppf(1-.025/len(tests),n-1)*d.sem()
        m=d.mean()
        records.append([key,n,m,m-e,m+e,m-b,m+b])
    ci=pd.DataFrame(records,columns=['contrast','n','diff','lo','hi','simultaneous_lo','simultaneous_hi'])
    ci.to_csv(dest/'locked_contrasts.csv',index=False,float_format='%.7f')
    print(means.T.round(3).to_string())
    print(ci.round(3).to_string(index=False))


def run(dest,n,workers):
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        args = [(s,m,8) for s in range(START,START+n) for m in ('M','Base')]
        raw = [row for batch in ex.map(tune,args,chunksize=4) for row in batch]
        screen = pd.DataFrame(raw,columns=['seed','mode','rate',*TARGETS])
        screen['tv'] = screen[list(TARGETS)].mean(axis=1)
        rates = screen.groupby(['rate','mode']).tv.mean().unstack()
        rates.to_csv(dest/'rate_screen.csv')
        rate = float(rates['M'].idxmin())
        print(rates.round(4), 'fixed',rate, flush=True)
        args=[(s,p,rate) for s in range(HOLDOUT,HOLDOUT+n) for p in PASSES]
        rows=[]
        means={}
        for row,fields in ex.map(locked,args,chunksize=4):
            rows.append(row)
            for name,(mass,err,clips) in fields.items():
                key=str(row['passes'])+'_'+name
                v=np.column_stack((mass.reshape(3,32),err,clips))
                means[key]=means.get(key,0)+v/n
        np.savez_compressed(dest/'fields.npz',**means)
    df=pd.DataFrame(rows)
    df.to_csv(dest/'locked.csv',index=False)
    analyze(df,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--n',type=int,default=500)
    args=p.parse_args()
    run(args.dest,args.n,args.workers)
