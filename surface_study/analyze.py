"""Summarize per-seed contrasts, not individual decisions or draws."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from .pilot import SCENES, TYPES, GEOM
from .check import HOLDOUT
MAIN={'material':('M/hybrid','Base/hybrid'),
      'old':('M/hybrid','MaskOld/hybrid'),
      'old_no_join':('M/none','MaskOld/none'),
      'pj_hybrid':('M/pj','M/hybrid'),
      'pj_count':('M/pj','M/random'),
      'pj_none':('M/pj','M/none')}
def ci(g,key,v,metric):
    a=v.to_numpy()
    assert np.isfinite(a).all()
    mu=a.mean()
    n=len(a)
    se=a.std(ddof=1)/np.sqrt(n)
    d=t.ppf(.975,n-1)*se
    return dict(g=g,contrast=key,metric=metric,n=n,delta=mu,low=mu-d,high=mu+d,
                p=2*t.sf(abs(mu)/se,n-1) if se>0 else float(mu==0))
def analyze(folder):
    check=pd.concat([pd.read_csv(folder/(g+'_check.csv')) for g in SCENES])
    check['strategy']=check.route+'/'+check.policy
    pilot=pd.concat([pd.read_csv(folder/(g+'.csv')) for g in GEOM+('meridians',)])
    pilot.groupby(['g','route','policy']).mean(numeric_only=True).drop(columns='seed').to_csv(folder/'pilot_means.csv')
    means=check.groupby(['g','strategy']).mean(numeric_only=True).drop(columns='seed')
    means.to_csv(folder/'means.csv')
    results=[]
    for g in SCENES:
        sel=check[check.g==g]
        for metric in ('diagonal','area_proxy','quarter','threeq'):
            df=sel.pivot(index='seed',columns='strategy',values=metric)
            assert list(df.index)==list(HOLDOUT)
            for key,(l,r) in MAIN.items():
                results.append(ci(g,key,df[l]-df[r],metric))
    f=pd.DataFrame(results)
    # Separate exploratory sensitivity analyses from the family of 24 primary contrasts.
    ids=f[f.metric=='diagonal'].sort_values('p').index
    f.loc[ids,'holm']=np.minimum(1,np.maximum.accumulate(f.loc[ids,'p'].to_numpy()*np.arange(len(ids),0,-1)))
    f.to_csv(folder/'contrasts.csv',index=False)
    sens=pd.concat([pd.read_csv(folder/(g+'_sensitivity.csv')) for g in GEOM+('meridians',)])
    res=sens[sens.view=='finer'].copy()
    res['shift']=res.diagonal-res.base_diagonal
    res['abs_shift']=res['shift'].abs()
    res.groupby(['g','policy'])[['shift','abs_shift']].mean().to_csv(folder/'resolution.csv')
    print(means.loc[(slice(None),'M/hybrid'),:].round(3).to_string())
    print(f[f.metric=='diagonal'].round(4).to_string(index=False))
    print(f[f.contrast.isin(['old','pj_none','pj_count'])].pivot(index=['g','contrast'],columns='metric',values='delta').round(3).to_string())
    print('Max 20-run mean shift 160 vs 640',res.groupby(['g','policy'])['shift'].mean().abs().max())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    analyze(p.parse_args().folder)
