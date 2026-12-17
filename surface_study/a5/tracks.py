"""Cross-check motion logs independently of the online collision filters."""
from hashlib import sha256
from itertools import combinations
import numpy as np
from scipy.spatial.transform import Rotation
from .common import seeds, B, H, PASSES
from .motion import DX,DZ,RADIUS,GAP,SPEED,OMEGA,atlas


def periodic_minimum(a,b):
    """Merge translation knots, then minimize squared distance on every time interval."""
    t = np.union1d(a[0],b[0])
    delta = np.stack([np.interp(t,a[0],a[k])-np.interp(t,b[0],b[k]) for k in (1,2)],axis=1)
    d = np.diff(delta,axis=0)
    start = delta[:-1].copy()
    start[:,0] = (start[:,0]+18*DX)%(36*DX)-18*DX
    best = np.inf
    for shift in [-36,0,36]:
        x = start + [shift*DX,0.]
        f = np.clip(-(x*d).sum(1)/np.maximum(1e-20,(d*d).sum(1)),0.,1.)
        best = min(best,np.linalg.norm(x+f[:,None]*d,axis=1).min())
    return best


def verify(dest,raw):
    arm = atlas(dest/'ur5')
    records = raw[(raw.setting=='execution') & raw.condition.isin(list('ABCD'))]
    near = np.inf
    count = 0
    for (platform,seed),g in records.groupby(['platform','seed']):
        with np.load(dest/f'{platform}-{seed}.npz',allow_pickle=False) as paths:
            if len(paths.files)!=8:
                raise ValueError('Missing routing trajectory')
            for row in g.itertuples():
                data = paths[row.condition+'_'+row.target]
                if len(data)!=row.steps or not np.isfinite(data).all():
                    raise ValueError('Missing or nonfinite steps')
                sampled,uv = [],[]
                for i in range(B):
                    m = data[data[:,0]==i]
                    if len(m)==0:
                        raise ValueError('Empty history')
                    _,t,depart,end,x,z,s,dz,idx,home = m.T
                    if ((depart<t).any() or (end<=depart).any() or (t[1:]<end[:-1]-1e-9).any()
                            or np.any((x[:-1]+s[:-1]-x[1:])%36) or np.any(z[:-1]+dz[:-1]!=z[1:])
                            or np.any(abs(s)!=1) or np.any(abs(dz)!=1) or x[0]!=home[0] or z[0]!=0):
                        raise ValueError('Trajectory discontinuity')
                    if platform=='fixed':
                        expected = [arm.index(int(h),int(u),int(v),int(a),int(b)) for h,u,v,a,b in zip(home,x,z,s,dz)]
                        if np.min(idx)<0 or not np.array_equal(idx,expected) or np.any(
                                end-depart<np.array(arm.minimum)[expected]-1e-9):
                            raise ValueError('Invalid atlas index or joint velocity')
                        joints = arm.knots[expected].copy()
                        joints[dz<0] = joints[dz<0,::-1]
                        if not np.allclose(joints[1:,0],joints[:-1,-1],rtol=0,atol=1e-10):
                            raise ValueError('Joint discontinuity')
                    else:
                        yaw = np.r_[np.pi/2,np.arctan2(dz*DZ,s*DX)]
                        if (np.any(end-depart<np.hypot(DX,DZ)/SPEED-1e-9) or
                            np.any(depart-t<abs(np.diff(np.unwrap(yaw)))/OMEGA-1e-9)):
                            raise ValueError('Drive limit')
                        u = x[0]+np.r_[0,s.cumsum()]
                        sampled.append((np.stack((depart,end),axis=1).ravel(),
                            np.stack((u[:-1],u[1:]),axis=1).ravel()*DX,
                            np.stack((z,z+dz),axis=1).ravel()*DZ))
                    if row.status=='complete':
                        points = np.column_stack((np.r_[x,(x[-1]+s[-1])%36],np.r_[z,z[-1]+dz[-1]]))
                        uv.append([points[p*H:p*H+H+1] for p in range(PASSES)])
                if row.status=='complete':
                    signature = np.array(uv,dtype='<i2').transpose(1,0,2,3).tobytes()
                    if sha256(signature).hexdigest()!=row.path:
                        raise ValueError('Scoring path does not match executed motion')
                if sampled:
                    near = min(near,*(periodic_minimum(a,b) for a,b in combinations(sampled,2)))
                count+=1
    if near<2*RADIUS+GAP-1e-10:
        raise ArithmeticError('Mobile robot collision')
    return dict(attempts=count,verified_motion_paths=int((records.status=='complete').sum()),
                min_mobile_center_m=near,required_mobile_m=2*RADIUS+GAP)


def example(dest):
    """Compact measured positions for the first planar pair and first UR5 B execution."""
    seed = seeds('planar')[0]
    with np.load(dest/f'planar-{seed}-1.npz') as z:
        pts = z['poses'][::8,:,:2].transpose(1,0,2)
        sidesteps = z['detours']
        sidesteps = sidesteps[sidesteps[:,2]==2]
        loc = z['poses'][sidesteps[:,0].astype(int),sidesteps[:,1].astype(int),:2]
    first = seeds('motion')[0]
    with np.load(dest/f'fixed-{first}.npz') as runs, np.load(dest/'ur5/workcell.npz') as z:
        hist = runs['B_blind']
        poses = z['poses']
        axis = Rotation.from_quat(poses[:,7,3:]).as_matrix()[:,:,0]
        tip = poses[:,7,:3]+.08*axis
        links = np.concatenate((poses[:,:,:3],tip[:,None,:]),axis=1)[z['points']]
        samples = []
        for i in range(4):
            m = hist[hist[:,0]==i]
            frames = links[m[:,8].astype(int)].copy()
            frames[m[:,7]<0] = frames[m[:,7]<0,::-1]
            times = np.linspace(m[:,2],m[:,3],frames.shape[1],axis=1).ravel()
            centers = frames.reshape(-1,8,3)[np.argmin(abs(times-150))]
            theta = i*np.pi/2
            c,s = np.cos(theta),np.sin(theta)
            samples.append(centers@np.array([[c,s,0],[-s,c,0],[0,0,1]]))
    return dict(planar_seed=seed,xy=pts.round(4).tolist(),yields=loc.round(4).tolist(),
                fixed_seed=first,links_and_tip=np.round(samples,5).tolist())
