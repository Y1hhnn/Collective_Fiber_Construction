"""Local Robotarium rollout. No remote submission, no material physics on the cut chart."""
import argparse
import csv
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from examples.robotarium.Fiber7_planar_free import (
    Loom, DT, H, B, SENSE, P_TURN, INERTIA, EPS, tape, slots, edge_for, xy,
    clash, start_poses, robotarium)

PASSES = 12


class Sheet(Loom):
    """Reuse differential drive, measured-arrival reservations, parking and yielding."""
    def __init__(self,seed,allow):
        super().__init__(seed,'free','M',allow_yield=allow)
        self.cfg = SimpleNamespace(ring=None,passes=PASSES,count=PASSES*H*B)
        self.noise = sum((tape(seed+400000*k)[3] for k in range(4)),[])
        self.stall = None

    def arrive(self,i,t,err):
        s,x,z,dz,start = self.moves[i]
        k = len(self.paths[i])-1
        self.done[min(z,z+dz)].append(min(x,x+s)+.5)
        self.paths[i].append(x+s)
        self.heading[i] = s
        self.events.append((t,i,k,x,z,s,dz,start,err))
        self.ready[i] = t+(math.ceil(1/DT) if (k+1)%H==0 else 0)
        self.moves[i] = None

    def propose(self,i,t,poses):
        k = len(self.paths[i])-1
        p,r = divmod(k,H)
        dz = 1 if p%2==0 else -1
        z = r if dz==1 else H-r
        x = self.paths[i][-1]
        dur,coin = self.noise[i+B*p][r]
        forced = coin<P_TURN
        pref = -self.heading[i] if forced else self.heading[i]
        seen = [q for q in self.done[min(z,z+dz)] if abs(x-q)<=SENSE]
        def rank(s):
            pressure = sum((SENSE+1-abs(x+.5*s-q))/(SENSE+1) for q in seen)
            val = 0 if forced else round(-pressure+INERTIA*(s==pref),9)
            return -self.loads[edge_for(x,z,s,dz)],val,s==pref
        choices = sorted(slots(self.cfg,self.home[i],x,p,r),key=rank,reverse=True)
        for s in choices:
            end = xy(x+s,z+dz)
            if any(clash(poses[i],end,poses[j],
                         self.goal[j] if self.moves[j] or self.parking[j] or self.dodge[j] else poses[j])
                   for j in range(B) if j!=i):
                continue
            self.goal[i] = end
            self.misses[i] = 0
            self.moves[i] = (s,x,z,dz,t)
            self.speed[i] = min(.166,.144/dur)
            self.loads[edge_for(x,z,s,dz)] += 1
            self.requests.append((t,i,k,choices[0],s,len(seen)))
            return
        self.waits[i] += 1
        self.misses[i] += 1
        self.ready[i] = t+5


class TimedRobotarium(robotarium.Robotarium):
    """Bound the simulator's initial approach separately from the weaving clock."""
    def step(self):
        if getattr(self,'initializing',False) and self._iteration>=int(900/DT):
            raise TimeoutError('Initial approach')
        return super().step()


def trial(seed,allow,show=False,dest=None,approach=False):
    # Robotarium samples initial poses via random.sample and waypoints via NumPy.
    random.seed(seed)
    np.random.seed(seed)
    loom = Sheet(seed,allow)
    try:
        r = TimedRobotarium(number_of_robots=B,initial_conditions=start_poses(),
                            skip_initialization=not approach,show_figure=show,sim_in_real_time=show)
    except TimeoutError:
        return dict(seed=seed,yielding=int(allow),status='initial_timeout',steps=0,seconds=0.,
                    wait_requests=0,detours=0,min_sep_m=None,max_endpoint_m=None,
                    collisions=None,bounds=None,actuators=None)
    if r.TIME_STEP!=DT:
        raise ValueError('Unexpected robot clock')
    limit = int(900/DT)
    history = np.empty((limit,B,3))
    for t in range(limit):
        x = r.get_poses()
        history[t] = x.T
        u = loom.update(x,t)
        if t==limit-1 and loom.stopped=='running':
            loom.stopped = 'timeout'
        if loom.stopped!='running':
            u.fill(0)
        r.set_velocities(np.arange(B),u)
        r.step()
        if loom.stopped!='running':
            break
    pos = history[:t+1,:,:2]
    a,b = np.triu_indices(B,1)
    sep = np.linalg.norm(pos[:,a]-pos[:,b],axis=2).min()
    err = max((e[-1] for e in loom.events),default=0.)
    if err>EPS or (loom.stopped=='complete')!=(len(loom.events)==B*H*PASSES):
        raise ArithmeticError('Invalid measured arrival')
    if dest:
        np.savez_compressed(dest/f'planar-{seed}-{int(allow)}.npz',
            poses=history[:t+1],events=loom.events,detours=loom.detours,requests=loom.requests)
    return dict(seed=seed,yielding=int(allow),status=loom.stopped,steps=len(loom.events),
        seconds=t*DT,wait_requests=sum(loom.waits),detours=sum(d[2]==1 for d in loom.detours),
        min_sep_m=sep,max_endpoint_m=err,collisions=r._errors.get('robots_too_close',0),
        bounds=r._errors.get('robots_outside_boundaries',0),
        actuators=r._errors.get('exceeded_actuator_limits',0))


def pair(args):
    seed,dest,approach = args
    return [trial(seed,allow,dest=dest,approach=approach) for allow in (False,True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--show',type=int,help='Show one seed with sidestepping in real time')
    ap.add_argument('--approach',action='store_true',help='Also simulate approach to start waypoints')
    a = ap.parse_args()
    a.dest.mkdir(parents=True,exist_ok=True)
    low,high = json.loads(Path(__file__).with_name('protocol.json').read_text())['seeds_inclusive']['planar']
    if a.show is not None:
        print(trial(a.show,True,show=True,approach=a.approach))
        return
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for values in pool.map(pair,[(s,a.dest,a.approach) for s in range(low,high+1)]):
            print(values[0]['seed'],[v['status'] for v in values],flush=True)
            rows.extend(values)
    with (a.dest/'planar.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
