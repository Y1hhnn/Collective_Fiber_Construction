"""Point-agent charts, support conditions and normal sampling. All references have area one."""
from collections import defaultdict, Counter
from heapq import heappush, heappop
import numpy as np
from fiber.construction import tape
from fiber.task import SENSE, P_TURN, INERTIA, PLATFORMS, REACH, W, distance
from open_surface.model import Contact, Run, B, H, K, PASSES, N, hybrid_ids, settle

GEOM = ('flat', 'saddle', 'cylinder', 'sphere', 'equator')
PRIMARY = ('saddle','cylinder','sphere')
R = 1/np.sqrt(2*np.pi*4.8)
WIDTH = .06*R
L = .5*R
A = .72
xx, ww = np.polynomial.legendre.leggauss(40)
SCALE = 1/np.sqrt(np.sum(ww[:,None]*ww*np.sqrt(1+A*A*(xx[:,None]**2+xx**2))))
RS = 1/np.sqrt(4*np.pi)
def family(g):
    if g=='meridians': return g
    return 'open' if g in ('flat','saddle') else 'closed' if g in ('sphere','equator','meridians') else 'periodic'

def sheet(span):
    return (span//B+(span%B)//2)%2

def panel(span,fam):
    if fam=='meridians': return (span%B+span//B)%4
    return sheet(span) if fam=='closed' else 0

def walk(seed, fam, mode='M', *, passes=PASSES, platform='mobile', bonus=None, audit=None,
         observation_log=None, flip_at=None, choose=None, chart=None, motion=None):
    """Specialization of open_surface.build for wrapping and a second chart.
    The same reservation, local pressure, noise and clock are used throughout.
    On the cylinder 'fixed' filters actions by distance from the initial base.
    A local routing bonus sees only the span start, current slot, band and move.
    An optional append-only audit receives the decision after it is made.
    In Study I, observation_log compares both masks before committing a move.
    flip_at=(agent, pass, step) changes the mask at that decision only (zero based).
    Neither option changes the draw order, contact detection or action availability.
    Study II may replace a tied-load, unforced choice using only local observations.
    """
    assert mode in ('M','Base','MaskOld') and fam in ('open','closed','periodic','meridians')
    if chart is not None and (fam!='meridians' or mode!='M' or choose is not None):
        raise ValueError('Only the meridian chart uses the geometry adapter')
    if motion is not None and fam!='periodic':
        raise ValueError('Motion checks are for the cylindrical workcell')
    periodic = fam=='periodic'
    if platform not in PLATFORMS or (not periodic and (platform=='fixed' or bonus is not None)):
        raise ValueError('Only the periodic cylinder supports platform and routing controls')
    if choose is not None and (not periodic or mode != 'M' or flip_at is not None or observation_log is not None):
        raise ValueError('Predictive routing requires M on the cylinder')
    probe = observation_log is not None
    if probe or flip_at is not None:
        if not periodic or mode == 'Base' or bonus is not None:
            raise ValueError('Observation experiments require target-blind M or MaskOld')
        if flip_at is not None and (not isinstance(flip_at, tuple) or len(flip_at) != 3 or
                any(type(v) is not int or not 0 <= v < n for v,n in zip(flip_at,(B,passes,H)))):
            raise ValueError('Invalid intervention address')
    w = W if periodic else H
    homes, starts, heading, noise = tape(seed)
    if type(passes) is not int or passes < 1:
        raise ValueError('passes must be a positive integer')
    # Preserve the historical 4-pass tape and its prefix across longer runs.
    block = 1
    while len(noise) < passes*B:
        noise += tape(seed + block*400000)[3]
        block += 1
    points = [[((homes[0]+(W//B)*i)%w, 0)] for i in range(B)] if periodic else [
        [(6,0)],[(17,H)],[(0,17)],[(H,6)]]
    if fam=='meridians': points=[[(x,0)] for x in (6,17,17,6)]
    if motion is not None:
        motion.start([path[0][0] for path in points])
    times = [[t] for t in starts[:B]]
    placed, loads, contacts = defaultdict(list), Counter(), []
    queue=[]
    for i in range(B):
        heappush(queue,(starts[i],1,i,0,None))
    while queue:
        t,dec,i,k,info=heappop(queue)
        p,r=divmod(k,H)
        span=B*p+i
        page=panel(span,fam)
        if not dec:
            if motion is not None:
                motion.arrive(i,t)
            end,key,slope=info
            points[i].append(end)
            times[i].append(t)
            for other,sign,half in placed[key]:
                if sign!=slope and other%B!=i:
                    contacts.append(Contact(span,other,*key[1:],2*r+1,half,t,slope,len(placed[key])))
            placed[key].append((span,slope,2*r+1))
            if k+1<H*passes:
                heappush(queue,(t+(1. if r==H-1 else 0.),1,i,k+1,None))
            continue
        axis=int(periodic or i<2 or fam=='meridians')
        lat=1-axis
        x=points[i][-1][lat]
        fwd=1 if fam=='meridians' or (p+(0 if periodic else i))%2==0 else -1
        band=r if fam=="meridians" else points[i][-1][axis]-(fwd<0)
        def cell(q):
            q=q%w if periodic else q
            return (page,q,band) if axis else (page,band,q)
        masked = (mode == 'MaskOld') != (flip_at == (i,p,r))
        seen=[]
        if probe:
            alternative = []
        if mode!='Base':
            for q in range(x-SENSE,x+SENSE):
                for other,_,_ in placed.get(cell(q),()):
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
        elif not periodic:
            directions = tuple(s for s in directions if 0<x+s<w)
        def rank(s, traces=seen):
            pressure=sum((SENSE+1-abs(x+.5*s-q))/(SENSE+1) for q in traces)
            target_term = bonus(points[i][p*H][0],x,band,s) if bonus is not None else 0.
            if chart is not None:
                target_term = chart.bonus(page,points[i][p*H][0],x,s)
            val=0 if forced else round(-pressure+INERTIA*(s==pref)+target_term,9)
            return (-loads[cell(min(x,x+s)),s*fwd],val,s==pref)
        s=max(directions,key=rank)
        if choose is not None and len(directions)==2 and not forced:
            # Slot reservations take precedence over either prediction or pressure.
            if loads[cell(x-1),-fwd] == loads[cell(x),fwd]:
                s=choose(i,p,r,x,band,points[i][p*H][0],points[i][0][0],pref,
                         tuple(seen),s)
                if s not in directions:
                    raise ValueError('Infeasible routing action')
        if (chart is not None and len(directions)==2 and not forced
                and loads[cell(x-1),-1]==loads[cell(x),1]):
            s=chart.route(page,p,r,x,points[i][p*H][0],points[i][0][0],pref,seen,s)
        if motion is not None:
            choice = motion.admit(i,t,x,points[i][-1][1],fwd,dt,s,directions)
            if choice is None:
                heappush(queue,(t+motion.retry,1,i,k,None))
                continue
            s,dt = choice
        if probe:
            other_choice = max(directions, key=lambda d: rank(d, alternative))
            free = len(directions)==2 and not forced and rank(-1)[0]==rank(1)[0]
            observation_log.append((i,p,r,free,abs(len(seen)-len(alternative)),s,other_choice))
        if audit is not None:
            audit.append((i,p,r,t,x,band,tuple(seen),directions,forced,pref,
                          tuple(rank(d) for d in directions),s))
        heading[i]=s
        key=cell(min(x,x+s))
        loads[key,s*fwd]+=1
        end=list(points[i][-1])
        end[lat]=(x+s)%w
        end[axis]+=fwd
        heappush(queue,(t+dt,0,i,k,(tuple(end),key,s*fwd)))
    uv=np.array([points[i][p*H:p*H+H+1] for p in range(passes) for i in range(B)])
    if fam=="meridians": uv[:,:,1]=np.arange(H+1)
    return Run(seed,mode,uv,np.asarray(times),contacts)

def xyz3(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1)

def surface(g,u,v,page=0,rise=0.):
    """Two square-to-disk equal-area charts for sphere. Warp latitude at their seam."""
    x,y=2*u-1,2*v-1
    if g in ('flat','saddle'):
        a,scale=(0.,.5) if g=='flat' else (A,SCALE)
        return scale*xyz3(x,y,a*x*y+rise*(1-x*x)*(1-y*y))
    if g=='cylinder':
        return R*xyz3(np.cos(2*np.pi*u),np.sin(2*np.pi*u),4.8*(v-.5))
    if g=='meridians':
        phi=(page+v)*np.pi/2
        d=np.sqrt(1-x*x)
        return RS*xyz3(d*np.cos(phi),d*np.sin(phi),x)
    if g not in ('equator','sphere'):
        raise ValueError(g)
    major=np.abs(x)>=np.abs(y)
    m=np.where(major,x,y)
    ratio=np.where(major,y,x)/np.where(m==0,1,m)
    phi=np.where(major,np.pi*ratio/4,np.pi/2-np.pi*ratio/4)+np.pi*(m<0)
    c=(1-2*page)*(1-m*m)
    z=c+(.45 if g=='sphere' else 0.)*(1-c*c)*np.sin(2*phi)
    d=np.sqrt(np.maximum(0.,1-z*z))
    return RS*xyz3(d*np.cos(phi),d*np.sin(phi),z)

def on_mold(h,g,rise=0.):
    n=len(h.uv)
    uv=np.empty((n,K+1,2))
    uv[:,::2]=h.uv
    diff=np.diff(h.uv,axis=1)
    if g=='cylinder':
        diff[...,0]=(diff[...,0]+18)%36-18
    uv[:,1::2]=h.uv[:,:-1]+diff*.5
    w=36 if g=='cylinder' else H
    return surface(g,uv[...,0]/w,uv[...,1]/H,np.broadcast_to(panel(np.arange(n),family(g)),(n,))[:,None],rise)

def samples(g,n):
    """Stratified samples. Sphere measured on longitude × z, independent of path charts."""
    assert n%4==0
    rng=np.random.default_rng(382941+n)
    j,i=np.mgrid[:n,:n]
    u=(i+rng.random(i.shape))/n
    v=(j+rng.random(i.shape))/n
    x,y=2*u-1,2*v-1
    if g in ('sphere','equator','meridians'):
        t=2*np.pi*u
        w=np.sqrt(1-y*y)
        p=RS*xyz3(w*np.cos(t),w*np.sin(t),y)
        normal=p/RS
    else:
        p=surface(g,u,v)
        if g=='cylinder':
            normal=xyz3(np.cos(2*np.pi*u),np.sin(2*np.pi*u),0)
        else:
            a=A if g=='saddle' else 0.
            normal=xyz3(-a*y,-a*x,1)
    weights=np.linalg.norm(normal,axis=-1)
    normal/=weights[...,None]
    return p,normal,weights/weights.sum(),(j*4//n)*4+i*4//n

def segments(h,xyz,chosen):
    # Collapse each exactly straight interval to one capsule axis.
    marks=np.zeros(xyz.shape[:2],bool)
    marks[:,[0,-1]]=True
    for j in chosen:
        c=h.contacts[j]
        marks[c.i,c.a]=marks[c.j,c.b]=True
    pts=xyz[marks]
    keep=np.nonzero(marks)[1][:-1]!=K
    return np.ascontiguousarray(np.stack((pts[:-1][keep],pts[1:][keep]),axis=1))

def thickness(xyz):
    inner=xyz[:,1:-1].reshape(-1,3)
    return np.linalg.svd(inner-inner.mean(0),compute_uv=False)[-1]/np.sqrt(len(inner))
