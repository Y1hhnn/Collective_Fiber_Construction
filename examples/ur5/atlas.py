"""Precompute individual UR5 joint paths and simultaneous inter-arm exclusion masks."""
import json
from pathlib import Path
from math import pi,cos,sin
import hashlib
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .robot import Cell,goal,FK,URDF,ANGLE,pb,compas_fab

# R=160 mm, vertical mounts at shoulder height z=0. EE x points inwards.
R=.16
MOUNT=.72
TOOL=.08
GAP=.003
N=8
ROOT=Path(__file__).resolve().parent

def md5less(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def keyspace():
    for z in range(25):
        for d in range(-6,7):
            if (z+d)%2:
                continue
            yield z,d,0
            if z<24:
                for s in (-1,1):
                    if abs(d+s)<=6:
                        yield z,d,s

def world(d,z):
    a=d*ANGLE
    return np.array([R*cos(a),R*sin(a),R*.2*(z-12)])

def sample(cell,q):
    cell.set(0,q)
    st=pb.getLinkStates(cell.bodies[0],list(range(8)),computeForwardKinematics=True,physicsClientId=cell.client)
    return np.asarray([tuple(s[0])+tuple(s[1]) for s in st]),st[7][4:6]

def solution(d,z):
    q=FK.inverse(goal(d,z,R,MOUNT,TOOL))[0]
    if q is None:
        raise ValueError('Unreachable elbow branch')
    return (np.array(q)+pi)%(2*pi)-pi

def build(directory,n=N):
    directory=Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    cell=Cell(R,MOUNT,TOOL)
    start=monotonic()
    ids={}
    joints=[];poses=[];bounds=[];envelopes=[]
    qmap={}
    maxpos=maxori=maxmid=0.
    # Binary STL convex hull vertices, in the inertial frame that Bullet reports.
    verts=[np.array(pb.getMeshData(cell.bodies[0],i,physicsClientId=cell.client)[1]) for i in range(7)]
    verts.append(np.array([(x,.006*cos(2*pi*k/32),.006*sin(2*pi*k/32)) for x in (0,TOOL) for k in range(32)]))
    radii=np.array([np.linalg.norm(v,axis=1).max() for v in verts])
    def state(d,z):
        nonlocal maxpos,maxori
        if (d,z) in ids:
            return ids[d,z]
        try:
            q=solution(d,z)
        except (ValueError,ZeroDivisionError):
            return -1
        if np.any(q<cell.limits[:,0]) or np.any(q>cell.limits[:,1]) or abs(sin(q[4]))<.04:
            return -1
        pose,(pt,rot)=sample(cell,q)
        self_hits,mold_hits=cell.local(0,GAP)
        if self_hits or mold_hits:
            return -1
        u=np.array(pb.getMatrixFromQuaternion(rot)).reshape(3,3)[:,0]
        err=np.linalg.norm(pt+TOOL*u-world(d,z))
        axis=np.array([-cos(d*ANGLE),-sin(d*ANGLE),0.])
        ferr=FK.forward(q)
        ref=goal(d,z,R,MOUNT,TOOL)
        if np.linalg.norm(np.array(ferr.point)-np.array(ref.point))>1e-7 or err>1e-6:
            raise ValueError('COMPAS and Bullet frames disagree')
        maxpos=max(maxpos,float(err))
        maxori=max(maxori,float(np.linalg.norm(u-axis)))
        idx=len(joints)
        ids[d,z]=idx
        joints.append(q)
        poses.append(pose)
        return idx
    valid={};invalid=[]
    for z,d,s in keyspace():
        idxs=[state(d+s*k/n,z+int(s!=0)*k/n) for k in range(n+1 if s else 1)]
        if min(idxs)<0:
            invalid.append((z,d,s))
            continue
        q=np.array([joints[i] for i in idxs])
        if s and np.abs(np.diff(q,axis=0)).max()>.15:
            invalid.append((z,d,s))
            continue
        valid[z,d,s]=idxs
    print('reachable',len(valid),'invalid',len(invalid),'states',len(joints),flush=True)
    # A slab is an undirected joint interpolation interval. Constants represent held poses.
    mid=[]; move=[]; pairs={}; keys=[]; refs=[]; speeds=[]; points=[]
    for key,idxs in valid.items():
        qi=np.array([joints[i] for i in idxs])
        ids2=[]
        for i,j in (zip(idxs,idxs[1:]) if len(idxs)>1 else [(idxs[0],idxs[0])]):
            a,b=np.array([poses[i],poses[j]])
            dq=joints[j]-joints[i]
            qm=(joints[i]+joints[j])*.5
            pos,(xyz,rot)=sample(cell,qm)
            z,d,s=key
            f=(len(ids2)+.5)/n if s else 0.
            tip=xyz+TOOL*np.array(pb.getMatrixFromQuaternion(rot)).reshape(3,3)[:,0]
            maxmid=max(maxmid,float(np.linalg.norm(tip-world(d+f*s,z+f))))
            if any(cell.local(0,GAP)):
                raise RuntimeError('Invalid midpoint '+str(key))
            # Bound motion of all points about the slab midpoint. Relative body rotations
            # and inertial origins at either endpoint bound endpoint motion. Include arc
            # interpolation remainder and a allowance for collision margins.
            A=Rotation.from_quat(pos[:,3:])
            disp=np.zeros(8)
            for end in (a,b):
                angle=(Rotation.from_quat(end[:,3:])*A.inv()).magnitude()
                disp=np.maximum(disp,np.linalg.norm(end[:,:3]-pos[:,:3],axis=1)+(radii+.008)*angle)
            disp+=1.7*np.sum(np.abs(dq))**2/32+1.e-7
            mid.append(qm);move.append(disp)
            ids2.append(len(mid)-1)
        keys.append(key)
        refs.append(ids2 if key[2] else ids2*n)
        speeds.append(float((np.max(np.abs(np.diff(qi,axis=0)),axis=0)*n/cell.limits[:,2]).max()) if key[2] else 0.)
        points.append(idxs if key[2] else idxs*(n+1))
    # Broad phase using actual Bullet AABBs at the joint midpoint, padded by link motion.
    p0=cell.bodies[0]
    boxes=[]
    for q,pad in zip(mid,move):
        cell.set(0,q)
        box=np.array([pb.getAABB(p0,k,physicsClientId=cell.client) for k in range(8)])
        box[:,0]-=pad[:,None]+GAP/2
        box[:,1]+=pad[:,None]+GAP/2
        boxes.append(box)
    boxes=np.array(boxes)
    move=np.array(move)
    mid=np.array(mid)
    print('slabs',len(mid),'maximum displacement',move.max(),'preprocessing',monotonic()-start,flush=True)
    def mask(k):
        # By axial symmetry there are only quarter-turn and half-turn pair tests.
        other=boxes.copy()
        for _ in range(k):
            x=other[:,:,:,0].copy()
            other[:,:,:,0]=-other[:,:,::-1,1]
            other[:,:,:,1]=x
        # Compact rejection by the 1-D extents of the whole arm and the individual links.
        lo=other[:,:,0].min(axis=1)
        hi=other[:,:,1].max(axis=1)
        blocked=np.zeros((len(mid),len(mid)),dtype=np.bool_)
        queries=0
        for i,box in enumerate(boxes):
            subset=np.where(np.all((hi>=box[:,0].min(axis=0))&(lo<=box[:,1].max(axis=0)),axis=1))[0]
            if len(subset)==0:
                continue
            idx=other[subset]
            possible=np.zeros(len(idx),bool)
            for a,b in box:
                possible|=np.any(np.all((idx[:,:,1]>=a)&(idx[:,:,0]<=b),axis=-1),axis=1)
            cell.set(0,mid[i])
            for j in subset[possible]:
                cell.set(k,mid[j])
                hits=cell.pair(0,k,GAP+move[i].max()+move[j].max())
                blocked[i,j]=any(h[8]<GAP+move[i,h[3]]+move[j,h[4]] for h in hits)
                queries+=1
            if i%500==0:print('mask',k,i,queries,round(monotonic()-start,1),flush=True)
        print('checked pairs',queries,'blocked',blocked.sum(),flush=True)
        return np.packbits(blocked,axis=1)
    quarter=mask(1)
    half=mask(2)
    np.savez_compressed(directory/'workcell.npz',keys=keys,refs=refs,points=points,limits=cell.limits,
                        joints=joints,poses=poses,minimum_time=speeds,n=n,quarter=quarter,half=half,
                        middle=mid,displacement=move)
    info=dict(model='UR5',compas_fab=compas_fab.__version__,radius=R,mount=MOUNT,tool=TOOL,gap=GAP,
              samples=n,knots=len(joints),slabs=len(mid),reachable=len(keys),excluded=invalid,
              joint_names=cell.names,limits=cell.limits.tolist(),max_speed_minimum_time_s=max(speeds),
              max_knot_error_m=maxpos,max_axis_error=maxori,max_mid_error_m=maxmid,
              urdf=md5less(URDF),mesh={p.name:md5less(p) for p in sorted((URDF.parents[1]/'meshes/ur5/collision').glob('*.stl'))},
              file=md5less(directory/'workcell.npz'))
    (directory/'workcell.json').write_text(json.dumps(info,indent=2)+'\n')
    cell.close()
    print(info['max_mid_error_m'],max(speeds),monotonic()-start)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'data')
    parser.add_argument('--sub',type=int,default=N)
    args=parser.parse_args()
    build(args.out,args.sub)
