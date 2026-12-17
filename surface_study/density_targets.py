"""Provisional 2 x 4 x 4 volumetric targets. No previous controller is changed."""
import argparse,json
from pathlib import Path
import numpy as np
from .density_screen import material_grid,walk,on_mold,hybrid_ids,solution
CALIBRATION=range(155000,155160)
SHAPE=(2,4,4)

def calibrate():
    """Observed inner-shell allocation by layer. This is a scale, not a feasibility proof."""
    rows=[]
    for seed in CALIBRATION:
        for route in ('Base','M'):
            h=walk(seed,'periodic',route)
            mold=on_mold(h,'cylinder')
            for ids in ([],hybrid_ids(h)):
                xyz,_=solution(h,mold,ids)
                mass=material_grid(mold,xyz,SHAPE)
                rows.append(4*mass[0].sum(axis=0)/mass.sum())
    return np.mean(rows,axis=0)

def make_targets(profile,amplitude=.10):
    """Conserve each azimuth-height column and each layer's two shell totals."""
    p=np.asarray(profile,dtype=float)
    if (p.shape!=(4,) or not np.isfinite(p).all() or not 0<=amplitude<=.5
        or np.min(p)<amplitude or np.max(p)>1-amplitude):
        raise ValueError('Amplitude exceeds available share')
    a,z=np.mgrid[:4,:4]
    contrast={'angle_uniform':np.zeros((4,4)),
              'diagonal':np.where((a-z)%4<2,1.,-1.),
              'checkerboard':np.where((a+z)%2==0,1.,-1.)}
    targets={}
    for key,c in contrast.items():
        inner=p[None,:]+amplitude*c
        targets[key]=np.stack((inner,1-inner),axis=0)/16
    return targets

def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    profile=calibrate()
    targets=make_targets(profile)
    out={'shape_r_theta_z':SHAPE,'calibration_seeds':[CALIBRATION.start,CALIBRATION.stop-1],
         'r_edges_over_R':[0,np.sqrt(.5),1],'theta_edges_deg':[0,90,180,270,360],
         'z_edges_over_H':[0,.25,.5,.75,1],'inner_baseline_by_height':profile.tolist(),
         'angular_modulation':.10,'total_material_fractions':{k:q.tolist() for k,q in targets.items()}}
    (folder/'target_examples.json').write_text(json.dumps(out,indent=2)+'\n')
    print(profile)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
