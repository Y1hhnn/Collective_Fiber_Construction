"""Independent arithmetic and geometry checks on the saved A1 validation set."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .validate import protocol, interval
from .model import (B,H,W,REACH,PLATFORMS,TARGETS,CONDITIONS,targets,simulate)


def no_join_cap(passes):
    """Fraction of one end quarter attributable to the inner cylinder.

    For an unclipped straight chord with end angle theta, at axial fraction u
    the squared radius is 1-4u(1-u)sin²(theta/2). The first span starts at home.
    """
    def cap(delta):
        sine2 = np.sin(np.pi*delta/W)**2
        if sine2 <= .5:
            return 0.
        entry = (1-np.sqrt(1-.5/sine2))/2
        return max(0.,1-4*entry)
    return (cap(REACH)+(passes-1)*cap(2*REACH))/passes


def check(dest):
    dest=Path(dest)
    cfg=protocol()
    dev=pd.read_csv(dest/'development.csv')
    da,db=cfg['seed_ranges_inclusive']['a1_development']
    if (set(dev.seed)!=set(range(da,db+1)) or dev.duplicated(['platform','seed','gain']).any()
            or len(dev)!=(db-da+1)*len(PLATFORMS)*len(cfg['gain_grid'])):
        raise ValueError('Incomplete development set')
    best=dev[dev.gain>0].groupby('gain').tv.mean().idxmin()
    if best!=cfg['rr_gain']:
        raise ValueError('Frozen weight disagrees with development screen')
    with np.load(dest/'runs.npz',allow_pickle=False) as a:
        mass=a['shares']
        paths=a['uv'].astype(int)
        route_names=a['route_names'].tolist()
        platforms=a['route_platforms']
        seeds=a['route_seeds']
        np.testing.assert_array_equal(a['targets'],TARGETS)
        s=pd.read_csv(dest/'scores.csv')
        for key in ('condition','seed','platform'):
            np.testing.assert_array_equal(a[key],s[key].values)
    first,last=cfg['seed_ranges_inclusive']['a1_validation']
    count=last-first+1
    if not (len(s)==count*len(PLATFORMS)*len(CONDITIONS) and
            set(s.seed)==set(range(first,last+1)) and
            not s.duplicated(['seed','platform','condition']).any()):
        raise ValueError('Unpaired validation set')
    p=cfg['passes']
    np.testing.assert_array_equal(np.repeat(np.arange(first,last+1),2),seeds)
    np.testing.assert_array_equal(np.tile(PLATFORMS,count),platforms)
    np.testing.assert_equal(paths.shape,(count*2,5,p*B,H+1,2))
    np.testing.assert_equal(mass.shape,(len(s),3,2,4,4))
    np.testing.assert_array_equal(paths[:,:,B:,0],paths[:,:,:-B,-1])
    np.testing.assert_array_equal(paths[:,route_names.index('MaskOld_blind'),:B],
                                  paths[:,route_names.index('M_blind'),:B])
    x,z=paths[...,0],paths[...,1]
    dx=np.abs(np.diff(x,axis=-1))
    if np.any((dx!=1)&(dx!=W-1)) or x.min()<0 or x.max()>=W:
        raise ValueError('Bad circumferential step')
    expected=np.tile(np.repeat([1,-1],B),p//2)
    if not np.all(np.diff(z,axis=-1)==expected[None,None,:,None]):
        raise ValueError('Bad axial step')
    home=x[:,0,0,0][:,None,None,None]+(np.arange(B*p)%B)[None,None,:,None]*(W//B)
    radius=np.abs((x-home+W//2)%W-W//2)
    fixed=platforms=='fixed'
    if radius[fixed].max()>REACH or radius[~fixed].max()<=REACH:
        raise ValueError('Platform control failed')
    if np.any(mass<0):
        raise ValueError('Negative amount')
    np.testing.assert_allclose(mass.sum(axis=(2,3)),.25,atol=1e-10,rtol=0)
    goal=targets()
    def tv(j,k):
        return 50*np.abs(mass[:,j]-goal[k]).sum((1,2,3))
    diag=np.stack([tv(i,i) for i in range(3)],axis=1)
    np.testing.assert_allclose(diag,s[list(TARGETS)],atol=1e-8,rtol=0)
    np.testing.assert_allclose(diag.mean(axis=1),s.tv,atol=1e-8,rtol=0)
    np.testing.assert_allclose((tv(1,2)+tv(2,1)-diag[:,1]-diag[:,2])/2,s.swap,atol=1e-8,rtol=0)
    for name in ('Base','A','B','A_nojoin','B_nojoin'):
        subset=mass[s.condition==name]
        np.testing.assert_array_equal(subset[:,0],subset[:,1])
        np.testing.assert_array_equal(subset[:,0],subset[:,2])
    for name in ('C','C_random','M_RJ'):
        np.testing.assert_array_equal(mass[s.condition==name,0],mass[s.condition=='B',0])
    end_cap=no_join_cap(p)
    unclipped=mass[(s.platform=='fixed')&s.condition.isin(['Base','A_nojoin','B_nojoin','C_nojoin'])]
    if (4*unclipped[:,:,0].sum(axis=2)[:,:,[0,-1]]).max()>end_cap+1e-9:
        raise ValueError('Unclipped end-zone limit violated')
    # Reconstruct complete runs without cache shortcuts, including unmodulated RR.
    checked=0
    for index in (0,1,len(seeds)-2,len(seeds)-1):
        seed,platform=int(seeds[index]),platforms[index]
        for cond,(mode,routing,rule) in CONDITIONS.items():
            unique=(s.seed==seed)&(s.platform==platform)&(s.condition==cond)
            for j,target in enumerate(TARGETS):
                h,ids,field=simulate(seed,platform,cond,target,gain=cfg['rr_gain'])
                name=mode+'_'+(target if routing=='RR' and j else 'blind')
                np.testing.assert_array_equal(h.uv,paths[index,route_names.index(name)])
                np.testing.assert_allclose(mass[unique,j][0],field,rtol=0,atol=1e-10)
                checked+=1
    # Diagnostic paired interaction estimates computed from the same seed block.
    w=s.pivot(index='seed',columns=['platform','condition'],values='tv')
    effects={k:w[k].B-w[k].A for k in PLATFORMS}
    coupling={k:effects[k]-(w[k].B_nojoin-w[k].A_nojoin) for k in PLATFORMS}
    result=dict(protocol=cfg['id'],paired_seeds=count,platform_seed_pairs=len(seeds),
                paths=int(len(seeds)*paths.shape[1]),depositions=int(np.prod(dx.shape)),
                score_rows=len(s),scored_fields=len(mass)*3,uncached_rechecks=checked,
                fixed_max_reach=int(radius[fixed].max()),mobile_max_reach=int(radius[~fixed].max()),
                seam_crossings=int((dx==W-1).sum()),fixed_no_join_end_band_cap=100*end_cap,
                target_end_band_inner_pct=(400*goal[0,0].sum(axis=0)[[0,-1]]).tolist(),
                observation_x_platform=interval(effects['mobile']-effects['fixed']),
                observation_x_joining={k:interval(v) for k,v in coupling.items()},
                observation_x_joining_x_platform=interval(coupling['mobile']-coupling['fixed']))
    (dest/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
