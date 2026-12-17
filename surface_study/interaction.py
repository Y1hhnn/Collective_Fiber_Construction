"""New cylinder pairs after screening. Test a difference of differences directly."""
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from .analyze import ci
from .pilot import features, save, solution, Sensor, error, walk, on_mold, hybrid_ids, TEST, TRAIN
from .check import HOLDOUT
EXTRA=range(154000,154500)
def run(folder):
    assert not set(EXTRA)&(set(TEST)|set(TRAIN)|set(HOLDOUT))
    g='cylinder'
    weights=np.asarray(json.loads((folder/'cylinder.json').read_text())['weights'])[:,1]
    sensor=Sensor(g,256)
    records=[]
    for seed in EXTRA:
        builds=[]
        for mode in ('MaskOld','M'):
            h=walk(seed,'periodic',mode)
            m=on_mold(h,g)
            y=np.einsum('ij,j->i',features(h,g),weights)
            builds.append((h,m,hybrid_ids(h),np.flatnonzero(y>0).tolist()))
        # Additional offline diagnostic. Equalize random clip counts across routes.
        equal_k=min(len(b[2]) for b in builds)
        for h,m,hy,pj in builds:
            def loss(ids):
                return error(sensor(solution(h,m,ids)[1]),sensor)[1]
            rng=random.Random(987104+seed)
            rk=[loss(rng.sample(range(len(h.contacts)),equal_k)) for _ in range(12)]
            records.append(dict(seed=seed,route=h.mode,contacts=len(h.contacts),hybrid_k=len(hy),pj_k=len(pj),
                                equal_k=equal_k,none=loss([]),hybrid=loss(hy),pj=loss(pj),equal=np.mean(rk)))
    save(folder,'interaction',records)
    df=pd.DataFrame(records).set_index(['route','seed']).sort_index()
    diff=df.loc['M']-df.loc['MaskOld']
    ds={'hybrid_minus_none':diff.hybrid-diff.none,'pj_minus_none':diff.pj-diff.none,
        'hybrid_minus_pj':diff.hybrid-diff.pj,'hybrid':diff.hybrid,'none':diff.none,'pj':diff.pj,
        'equal':diff.equal,'pj_vs_none_M':df.loc['M'].pj-df.loc['M'].none,
        'pj_vs_none_MaskOld':df.loc['MaskOld'].pj-df.loc['MaskOld'].none}
    out=pd.DataFrame([ci(g,k,v,'diagonal') for k,v in ds.items()])
    ix=out.sort_values('p').index
    out.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(out.loc[ix,'p'].to_numpy()*np.arange(len(ix),0,-1)))
    out.to_csv(folder/'interaction_ci.csv',index=False)
    print(df.groupby(level=0).mean().round(4).to_string())
    print(out.round(5).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
