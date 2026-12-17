"""Independent sampled checks in the COMPAS FAB and PyBullet environment."""
import argparse
import json
from pathlib import Path

import numpy as np
from examples.ur5.atlas import R, MOUNT, TOOL, GAP, URDF, md5less, world
from examples.ur5.robot import Cell, pb
from .motion import Atlas


def check(folder):
    cfg = json.loads((folder/'ur5/workcell.json').read_text())
    atlas = Atlas(folder/'ur5')
    if (md5less(URDF)!=cfg['urdf'] or any(
        md5less(URDF.parents[1]/'meshes/ur5/collision'/name)!=h for name,h in cfg['mesh'].items())):
        raise ValueError('Wrong URDF or collision meshes')
    cell = Cell(R,MOUNT,TOOL)
    local,maxerr,minbody = 0,0.,.025
    samples = []
    try:
        for (z,d,s),idx in atlas.keys.items():
            if not s:
                continue
            q = atlas.knots[idx]
            for j in range(atlas.n):
                for f in (.25,.75):
                    cell.set(0,q[j]+f*(q[j+1]-q[j]))
                    for hit in sum(cell.local(0,.025),[]):
                        minbody = min(minbody,hit[8])
                    pt,rot = pb.getLinkState(cell.bodies[0],7,computeForwardKinematics=True,
                                             physicsClientId=cell.client)[4:6]
                    axis = np.array(pb.getMatrixFromQuaternion(rot)).reshape(3,3)[:,0]
                    u = (j+f)/atlas.n
                    maxerr = max(maxerr,np.linalg.norm(pt+TOOL*axis-world(d+s*u,z+u)))
                    local += 1
        # First seed, all eight routing paths. Held arms remain physical obstacles.
        seed = json.loads(Path(__file__).with_name('protocol.json').read_text())['seeds_inclusive']['motion'][0]
        with np.load(folder/f'fixed-{seed}.npz',allow_pickle=False) as tracks:
            for name in tracks.files:
                hist = tracks[name]
                grid = np.arange(0,hist[:,3].max()+.1,.1)
                values = []
                for i in range(4):
                    moves = hist[hist[:,0]==i]
                    if not len(moves):
                        raise ValueError('No track for an arm')
                    q = atlas.knots[moves[:,8].astype(int)].copy()
                    q[moves[:,7]<0] = q[moves[:,7]<0,::-1]
                    times = np.linspace(moves[:,2],moves[:,3],atlas.n+1,axis=1).ravel()
                    values.append(np.stack([np.interp(grid,times,v) for v in q.reshape(-1,6).T],axis=1))
                near = .1
                for frame in zip(*values):
                    for i,pose in enumerate(frame):
                        cell.set(i,pose)
                        for j in range(i):
                            for hit in cell.pair(i,j,.1):
                                near = min(near,hit[8])
                samples.append(dict(route=name,frames=len(grid),min_pair_m=near))
    finally:
        cell.close()
    if minbody<GAP or min(x['min_pair_m'] for x in samples)<GAP or maxerr>.0002:
        raise ArithmeticError('Failed sampled mesh clearance or tip check')
    result = dict(seed=seed,step_s=.1,poses=local,max_tip_m=maxerr,min_body_m=minbody,
                  gap_m=GAP,paths=samples,valid=cfg['reachable'],excluded=len(cfg['excluded']),
                  compas_fab=cfg['compas_fab'],urdf=cfg['urdf'],knots=cfg['knots'],
                  substeps=cfg['samples'],max_mid_error_m=cfg['max_mid_error_m'])
    (folder/'mesh.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    check(parser.parse_args().dest)
