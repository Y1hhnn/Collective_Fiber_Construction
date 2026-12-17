"""Freeze spherical demand from target-blind calibration only."""
import json
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ..a1.model import targets, TARGETS
from .common import seeds, sphere_field, walk, select, PASSES


def sample(seed):
    out = []
    for mode in ('MaskOld','M'):
        h = walk(seed,'meridians',mode,passes=PASSES)
        out.append(sphere_field(h,select(h,.30))[0])
    return out


def profile(fields):
    polar = fields.sum(axis=(1,2)).mean(0)
    frac = fields[:,0]/np.maximum(fields.sum(1),1e-15)
    ratios = fields[:,0].sum((0,1))/fields.sum((0,1,2))
    lo,hi = frac.min((0,1)),frac.max((0,1))
    amplitude = np.minimum(.10,np.minimum(ratios-lo,hi-ratios))
    if not np.all(amplitude>0):
        raise ValueError('No two-sided modulation support')
    sign = np.sign(targets()[:,0]-targets()[0,0])
    inner = ratios+sign*amplitude
    q = np.stack((inner,1-inner),axis=1)*polar/4
    np.testing.assert_allclose(q.sum((1,2,3)),1.,atol=1e-12)
    np.testing.assert_allclose(q.sum(2),np.repeat(q[:1].sum(2),3,axis=0),atol=1e-12)
    return dict(polar_mass=polar.tolist(),inner_ratio=ratios.tolist(),amplitude=amplitude.tolist(),
                minimum=lo.tolist(),maximum=hi.tolist(),targets=dict(zip(TARGETS,q.tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(6) as pool:
        fields = np.concatenate(list(pool.map(sample,seeds('calibration'))))
    cfg = profile(fields)
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    args.dest.write_text(json.dumps(cfg,indent=2)+'\n')
    print({k:v for k,v in cfg.items() if k!='targets'})


if __name__=='__main__':
    main()
