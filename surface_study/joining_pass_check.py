"""Check the proposed 12-pass primary condition on a separate set of 500 seeds.

Retain the locked 30% M comparator from the 8-pass scan. Test the 12-pass
minimum of the same rate grid, and thin the 12-pass process to approximately
match the mean clip count per pass observed at 8 passes (18%). No global quota.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from .joining_rate import tune, walk, on_mold, evaluate, select, fixed_rules, START, TARGETS, discrimination

NEW = 160000


def run_one(args):
    seed,rate = args
    out = {'seed':seed}
    for p in (8,12):
        h=walk(seed,'periodic','M',passes=p)
        m=on_mold(h,'cylinder')
        rules=fixed_rules(h)
        cache={}
        def get(y):
            key=tuple(y)
            if key not in cache:
                cache[key]=evaluate(h,m,y)
            return cache[key]
        for label,r in [('fixed',.30),('tuned',rate),('thin',.18 if p==12 else .30)]:
            joint=[select(h,r,j) for j in range(3)]
            items=[get(y) for y in joint]
            err=np.stack([v[0][3:] for v in items])
            v=discrimination([u[1] for u in items],err)
            key=label+str(p)
            out[key+'_blind']=get(select(h,r))[0][3:].mean()
            out[key+'_clips']=np.mean(list(map(len,joint)))
            for k,val in zip(('tv','distance','swap','recognition',*TARGETS),v):
                out[key+'_'+k]=val
        for name in ('NoJoin','Spacing','Hybrid','Random50'):
            out[name+str(p)]=get(rules[name])[0][3:].mean()
        b = walk(seed,'periodic','Base',passes=p)
        out['Base'+str(p)]=evaluate(b,on_mold(b,'cylinder'),[])[0][3:].mean()
        if p==12:
            import random
            rng=random.Random(seed+9100000)
            for j,name in enumerate(TARGETS[1:],1):
                k=len(select(h,.3,j))
                out['equalK_'+name]=np.mean([get(sorted(rng.sample(range(len(h.contacts)),k)))[0][3+j] for _ in range(8)])
    return out


def run(dest,n,workers):
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        args=[(s,m,12) for s in range(START,START+n) for m in ('M','Base')]
        raw=[r for batch in ex.map(tune,args,chunksize=4) for r in batch]
        screen=pd.DataFrame(raw,columns=['seed','mode','rate',*TARGETS])
        screen['tv']=screen[list(TARGETS)].mean(axis=1)
        scan=screen.groupby(['rate','mode']).tv.mean().unstack()
        scan.to_csv(dest/'rate_screen_12.csv')
        rate=float(scan['M'].idxmin())
        print(scan.round(3),flush=True)
        df=pd.DataFrame(ex.map(run_one,[(s,rate) for s in range(NEW,NEW+n)],chunksize=4))
    df.to_csv(dest/'pass_check.csv',index=False)
    print(df.mean().round(3).to_string())
    comparisons={}
    for key in ('fixed12','thin12'):
        for var in ('tv','swap','recognition'):
            comparisons[key+' minus fixed8 '+var]=df[key+'_'+var]-df['fixed8_'+var]
    for b in ('Hybrid12','Spacing12','NoJoin12','Base12','Random5012','tuned12_blind','thin12_blind'):
        comparisons['fixed12_blind minus '+b]=df.fixed12_blind-df[b]
    comparisons['fixed12 target minus blind']=df.fixed12_tv-df.fixed12_blind
    for name in TARGETS[1:]:
        comparisons['fixed12 target minus equalK '+name]=df['fixed12_'+name]-df['equalK_'+name]
    rows=[]
    for key,d in comparisons.items():
        e=t.ppf(.975,n-1)*d.sem()
        b=t.ppf(1-.025/len(comparisons),n-1)*d.sem()
        m=d.mean()
        rows.append([key,n,m,m-e,m+e,m-b,m+b])
    tab=pd.DataFrame(rows,columns=['contrast','n','diff','lo','hi','simultaneous_lo','simultaneous_hi'])
    tab.to_csv(dest/'pass_contrasts.csv',index=False,float_format='%.7f')
    print(tab.round(3).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--n',type=int,default=500)
    a=p.parse_args()
    run(a.dest,a.n,a.workers)
