"""Online motion reservations for the 12-pass cylindrical executions."""

from functools import lru_cache
from math import atan2, cos, sin, pi, hypot, inf
from hashlib import sha256
from typing import NamedTuple
import json
import numpy as np

class Stopped(RuntimeError):
    """An incomplete execution. Its seed stays in the denominator."""


R = .16
DX,DZ = R*2*pi/36,R*.2
RADIUS,GAP = .016,.0016
SPEED,OMEGA = .06,pi/2


class Move(NamedTuple):
    i: int
    start: float
    depart: float
    end: float
    x: int
    z: int
    s: int
    dz: int
    idx: int
    home: int

    def position(self,t):
        u = 0 if not self.s else min(1.,max(0.,(t-self.depart)/(self.end-self.depart)))
        return self.x+u*self.s,self.z+u*self.dz


def separation(a,b):
    """Exact minimum along two piecewise linear center tracks in a periodic chart."""
    low = max(a.start,b.start)
    cuts = sorted({low,max(a.end,b.end,low),*(t for t in (a.depart,b.depart,a.end,b.end) if t>low)})
    best = inf
    for t,t1 in zip(cuts,cuts[1:] or cuts):
        x,y = a.position(t)
        z,w = b.position(t)
        u,v = a.position(t1)
        r,s = b.position(t1)
        dx,dy = (u-x-r+z)*DX,(v-y-s+w)*DZ
        for shift in (-36,0,36):
            X,Y = (x-z+shift)*DX,(y-w)*DZ
            f = np.clip(-(X*dx+Y*dy)/max(1e-24,dx*dx+dy*dy),0.,1.)
            best = min(best,hypot(X+dx*f,Y+dy*f))
    return best


class Atlas:
    def __init__(self,folder):
        cfg = json.loads((folder/'workcell.json').read_text())
        file = folder/'workcell.npz'
        if (sha256(file.read_bytes()).hexdigest()!=cfg['file'] or
                (cfg['radius'],cfg['mount'],cfg['tool'],cfg['gap'])!=(R,.72,.08,.003)):
            raise ValueError('Mismatched workcell')
        with np.load(file,allow_pickle=False) as z:
            self.n = int(z['n'])
            self.keys = {tuple(key):i for i,key in enumerate(z['keys'].tolist())}
            self.refs = z['refs'].tolist()
            self.minimum = z['minimum_time'].tolist()
            self.masks = {n:np.unpackbits(z[key],axis=1)[:,:len(z['middle'])]
                          for n,key in ((1,'quarter'),(2,'half'))}
            q = z['joints']
            if (np.any(q<z['limits'][:,0]) or np.any(q>z['limits'][:,1])
                    or np.max(abs(np.diff(q[z['points']],axis=1)))>.15):
                raise ValueError('Joint limits or discontinuity')
            durations = (np.abs(np.diff(q[z['points']],axis=1))*self.n/z['limits'][:,2]).max((1,2))
            np.testing.assert_allclose(durations,self.minimum,atol=1e-10)
            self.knots = q[z['points']]

    def index(self,home,x,z,s,dz):
        d = (x-home+18)%36-18
        return self.keys.get((z-1,d+s,-s) if dz<0 else (z,d,s),-1)

    def windows(self,m):
        ids = self.refs[m.idx]
        if not m.s:
            return [(m.start,inf,ids[0])]
        seq = ids if m.dz>0 else ids[::-1]
        dt = (m.end-m.start)/self.n
        # Include each endpoint in its surrounding swept slab, including a held final pose.
        return [(m.start+k*dt,m.start+(k+1)*dt if k+1<self.n else inf,v)
                for k,v in enumerate(seq)]

    def blocked(self,a,b):
        k = (b.i-a.i)%4
        if k==3:
            return self.blocked(b,a)
        mask = self.masks[k]
        x,y = self.windows(a),self.windows(b)
        j = 0
        for lo,hi,v in x:
            while j<len(y) and y[j][1]<lo:
                j+=1
            for start,end,u in y[j:]:
                if start>hi:
                    break
                if mask[v,u]:
                    return True
        return False


@lru_cache(2)
def atlas(folder):
    return Atlas(folder)


class Motion:
    retry = .10

    def __init__(self,platform,folder):
        self.arm = atlas(folder) if platform=='fixed' else None
        self.last = self.clock = self.steps = self.waits = self.alternates = 0
        self.unreachable = self.conflicts = 0
        self.yaw = [pi/2]*4
        self.history = []
        self.active = {}

    def hold(self,i,t,x,z):
        idx = self.arm.index(self.home[i],x,z,0,0) if self.arm else -1
        if self.arm and idx<0:
            raise ValueError('Unreachable hold')
        self.active[i] = Move(i,t,t,t,x,z,0,0,idx,self.home[i])

    def start(self,home):
        self.home = home
        for i,x in enumerate(home):
            self.hold(i,0.,x,0)

    def arrive(self,i,t):
        m = self.active[i]
        if abs(m.end-t)>1e-8 or not m.s:
            raise ValueError('Arrival time mismatch')
        self.clock = self.last = t
        self.steps += 1
        self.hold(i,t,(m.x+m.s)%36,m.z+m.dz)

    def admit(self,i,t,x,z,dz,dt,best,directions):
        self.clock = t
        if t>900:
            raise Stopped('timeout')
        if t-self.last>5 and all(not m.s for m in self.active.values()):
            raise Stopped('blocked')
        for s in (best,-best):
            if s not in directions:
                continue
            yaw = atan2(dz*DZ,s*DX)
            if self.arm:
                idx = self.arm.index(self.home[i],x,z,s,dz)
                if idx<0:
                    self.unreachable+=1
                    continue
                start,duration = t,max(dt,self.arm.minimum[idx])
            else:
                rot = yaw-self.yaw[i]
                idx = -1
                start = t+abs(atan2(sin(rot),cos(rot)))/OMEGA
                duration = max(dt,hypot(DX,DZ)/SPEED)
            m = Move(i,t,start,start+duration,x,z,s,dz,idx,self.home[i])
            others = [v for j,v in self.active.items() if j!=i]
            if self.arm:
                conflict = any(self.arm.blocked(m,b) for b in others)
            else:
                near = min((separation(m,b) for b in others
                            if abs(z-b.z)<=4 and abs((x-b.x+18)%36-18)<=4),default=inf)
                conflict = near<2*RADIUS+GAP
            if conflict:
                self.conflicts+=1
                continue
            self.active[i] = m
            self.history.append(m)
            self.yaw[i] = yaw
            self.alternates += int(s!=best)
            return s,m.end-t
        self.waits+=1
        return None

    def report(self):
        return dict(steps=self.steps,seconds=self.clock,wait_robot_s=self.waits*self.retry,
                    alternates=self.alternates,ik_rejected=self.unreachable,conflicts=self.conflicts)
