"""Asynchronous deposition and surface coordinates on the periodic cylinder."""
from collections import defaultdict
from heapq import heappush, heappop

import numpy as np

from .task import B, W, H, K, SENSE, STREAMS, P_TURN, INERTIA, PLATFORMS, REACH, tape, distance
from .release import Contact, Run

R = 1/np.sqrt(2*np.pi*4.8)


def material_pressure(midpoint, traces):
    """Quadratic kernel on visible midpoints, already unwrapped around the seam."""
    return sum(((SENSE+1-abs(midpoint-q))/(SENSE+1))**2 for q in traces)


def walk(seed, fam, mode='M', *, passes=12, platform='mobile', bonus=None, audit=None,
         observation_log=None, flip_at=None, choose=None, motion=None,
         pressure_weight=1., heading_weight=INERTIA, feedback=None, pressure_bonus=None):
    """Advance four asynchronous robots on a periodic cylinder.
    Only completed traces enter the pressure. Departures never reserve edges.
    On the cylinder 'fixed' filters actions by distance from the initial base.
    The pressure callback also gets the causal step and span indices.
    An optional append-only audit receives the decision after it is made.
    The optional observation_log compares two masks before committing a move.
    flip_at=(agent, pass, step) changes the mask at that decision only (zero based).
    Neither option changes the draw order, contact detection or action availability.
    Study II may replace a two-way, unforced choice using only local observations.
    """
    if mode not in ('M', 'Base', 'SelfHistory', 'MaskOld') or fam != 'periodic':
        raise ValueError('Unknown observation mode or chart')
    if platform not in PLATFORMS:
        raise ValueError('Unknown platform')
    if choose is not None and (mode != 'M' or flip_at is not None or observation_log is not None):
        raise ValueError('Predictive routing requires M on the cylinder')
    probe = observation_log is not None
    if probe or flip_at is not None:
        if mode not in ('M', 'MaskOld') or bonus is not None:
            raise ValueError('Observation experiments require target-blind M or MaskOld')
        if flip_at is not None and (not isinstance(flip_at, tuple) or len(flip_at) != 3 or
                any(type(v) is not int or not 0 <= v < n for v,n in zip(flip_at,(B,passes,H)))):
            raise ValueError('Invalid intervention address')
    homes, starts, heading, noise = tape(seed)
    if type(passes) is not int or passes < 1:
        raise ValueError('passes must be a positive integer')
    # Generate independent blocks while preserving the initial clock sequence.
    block = 1
    while len(noise) < passes*B:
        noise += tape(seed + block*STREAMS['tape_block'])[3]
        block += 1
    origin = [(homes[0]+(W//B)*i) % W for i in range(B)]
    points = [[(x, 0)] for x in origin]
    if motion is not None:
        motion.start([path[0][0] for path in points])
    times = [[t] for t in starts[:B]]
    placed, contacts = defaultdict(list), []
    queue=[]
    for i in range(B):
        heappush(queue,(starts[i],1,i,0,None))
    while queue:
        t,dec,i,k,info=heappop(queue)
        p,r=divmod(k,H)
        span=B*p+i
        if not dec:
            if motion is not None:
                motion.arrive(i,t)
            end,key,slope=info
            points[i].append(end)
            times[i].append(t)
            for other,sign,half in placed[key]:
                if sign!=slope and other%B!=i:
                    contacts.append(Contact(span,other,*key,2*r+1,half,t,slope,len(placed[key])))
            placed[key].append((span,slope,2*r+1))
            if k+1<H*passes:
                heappush(queue,(t+(1. if r==H-1 else 0.),1,i,k+1,None))
            continue
        x=points[i][-1][0]
        fwd=1 if p%2==0 else -1
        band=points[i][-1][1]-(fwd<0)
        def cell(q):
            return (q%W,band)
        masked = (mode == 'MaskOld') != (flip_at == (i,p,r))
        seen=[]
        if probe:
            alternative = []
        if mode!='Base':
            for q in range(x-SENSE,x+SENSE):
                for other,_,_ in placed.get(cell(q),()):
                    # Restrict only local pressure. Physical contacts stay shared.
                    if mode == 'SelfHistory' and other % B != i:
                        continue
                    old = other%B!=i and other//B<p
                    if not (masked and old):
                        seen.append(q+.5)
                    if probe and (masked or not old):
                        alternative.append(q+.5)
        dt,coin=noise[span][r]
        forced=coin<P_TURN
        pref=-heading[i] if forced else heading[i]
        directions = (-1, 1)
        if platform=='fixed':
            home = points[i][0][0]
            directions = tuple(s for s in directions if distance(x+s, home) <= REACH)
        def rank(s, traces=seen):
            pressure=material_pressure(x+.5*s, traces)
            target_term = bonus(points[i][p*H][0],x,band,s) if bonus is not None else 0.
            if pressure_bonus is not None:
                target_term += pressure_bonus(points[i][p*H][0],x,band,s,pressure,r,span)
            val=0 if forced else round(-pressure_weight*pressure+heading_weight*(s==pref)+target_term,9)
            return val,s==pref
        s=max(directions,key=rank)
        free = len(directions)==2 and not forced
        if feedback is not None and free:
            feedback[0] += 1
            feedback[1] += int(s != max(directions, key=lambda d: rank(d, ())))
        if choose is not None and free:
            s=choose(i,p,r,x,band,points[i][p*H][0],points[i][0][0],pref,
                     tuple(seen),s)
            if s not in directions:
                raise ValueError('Infeasible routing action')
        if motion is not None:
            choice = motion.admit(i,t,x,points[i][-1][1],fwd,dt,s,directions)
            if choice is None:
                heappush(queue,(t+motion.retry,1,i,k,None))
                continue
            s,dt = choice
        if probe:
            other_choice = max(directions, key=lambda d: rank(d, alternative))
            observation_log.append((i,p,r,free,abs(len(seen)-len(alternative)),s,other_choice))
        if audit is not None:
            audit.append((i,p,r,t,x,band,tuple(seen),directions,forced,pref,
                          tuple(rank(d) for d in directions),s))
        heading[i]=s
        key=cell(min(x,x+s))
        end=list(points[i][-1])
        end[0]=(x+s)%W
        end[1]+=fwd
        heappush(queue,(t+dt,0,i,k,(tuple(end),key,s*fwd)))
    uv=np.array([points[i][p*H:p*H+H+1] for p in range(passes) for i in range(B)])
    return Run(seed,mode,uv,np.asarray(times),contacts)


def xyz3(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1)


def surface(g,u,v):
    """Map normalized cylinder coordinates to XYZ."""
    if g != 'cylinder':
        raise ValueError(g)
    return R*xyz3(np.cos(2*np.pi*u),np.sin(2*np.pi*u),4.8*(v-.5))


def on_mold(h, g):
    """Include half-step crossings, unwrapping the cylinder seam before interpolation."""
    n = len(h.uv)
    uv = np.empty((n, K+1, 2))
    uv[:, ::2] = h.uv
    diff = np.diff(h.uv, axis=1)
    diff[..., 0] = (diff[..., 0] + W//2) % W - W//2
    uv[:, 1::2] = h.uv[:, :-1] + diff*.5
    return surface(g, uv[..., 0]/W, uv[..., 1]/H)


def check_path(h, platform, passes):
    """Fail loudly on broken continuity, non-unit moves, reach or malformed event times."""
    uv = h.uv
    if uv.shape != (B*passes,H+1,2) or h.times.shape != (B,passes*H+1):
        raise ValueError('Incomplete construction')
    x,z = uv[:,:,0],uv[:,:,1]
    home = (x[0,0]+np.arange(B)*(W//B))%W
    radius = np.abs((x-np.tile(home,passes)[:,None]+W//2)%W-W//2)
    steps = np.abs(np.diff(x,axis=1))
    expected_z = np.arange(H+1)
    expected_z = np.where((np.arange(B*passes)//B%2)[:,None], H-expected_z,expected_z)
    if (not np.array_equal(x[:B,0],home) or not np.array_equal(uv[B:,0],uv[:-B,-1])
            or np.any(x<0) or np.any(x>=W) or not np.all((steps==1)|(steps==W-1))
            or not np.array_equal(z,expected_z)
            or not np.isfinite(h.times).all() or not np.all(np.diff(h.times,axis=1)>0)):
        raise ValueError('Invalid motion or discontinuity')
    if platform == 'fixed' and radius.max()>REACH:
        raise ValueError('Arm reach exceeded')
    return dict(max_reach=radius.max(),seams=(steps==W-1).sum(),crossings=len(h.contacts))
