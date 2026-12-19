"""Independent observation and contact reconstruction."""
from collections import defaultdict
import numpy as np
from .release import Contact
from .task import B, H, SENSE, W, PASSES


def verify_history(h, arm, log):
    """Rebuild arrivals from the final spans and clocks, independently of the walker."""
    bands, cells = defaultdict(list), defaultdict(list)
    arrivals = []
    for span,points in enumerate(h.uv.tolist()):
        lap,owner = divmod(span,B)
        for r,((x,z),(y,w)) in enumerate(zip(points,points[1:])):
            step = (y-x+W//2)%W-W//2
            band = min(z,w)
            u = (x-(step<0))%W
            t = h.times[owner,lap*H+r+1]
            bands[band].append((t,owner,u+.5))
            arrivals.append((t,owner,span,u,band,2*r+1,step*(w-z)))
    contacts = []
    for t,owner,span,u,v,a,slope in sorted(arrivals):
        earlier = cells[u,v]
        for j,b,other in earlier:
            if j%B!=owner and slope!=other:
                contacts.append(Contact(span,j,u,v,a,b,t,slope,len(earlier)))
        earlier.append((span,a,slope))
    if contacts!=h.contacts:
        raise ValueError('Crossings disagree with the ordered physical arrivals')
    if len(log)!=B*PASSES*H:
        raise ValueError('Incomplete routing log')
    for owner,lap,r,t,x,band,seen,options,forced,pref,ranks,action in log:
        visible = []
        if arm!='A':
            for arrival,robot,midpoint in bands[band]:
                if arrival>t or (arm=='B' and owner!=robot):
                    continue
                delta = (midpoint-x+W//2)%W-W//2
                if abs(delta)<=SENSE:
                    visible.append(x+delta)
        if tuple(sorted(visible))!=seen:
            raise ValueError('Routing observation violates fiber visibility')
        path = h.uv[lap*B+owner]
        if (action not in options or len(ranks)!=len(options)
                or x!=path[r,0] or (x+action)%W!=path[r+1,0]
                or any(len(rank)!=2 or rank[1]!=(s==pref) for s,rank in zip(options,ranks))
                or (forced and pref in options and action!=pref)):
            raise ValueError('Invalid action or direction preference')


def expected_joints(h, demand, arm, weights, gradients=None, *, target=None):
    """Independent RJ check using a fresh array of accumulated local pressure."""
    from .policy import LinearWeights, reference_slots
    slots = None
    if isinstance(weights, LinearWeights):
        if target is None:
            raise ValueError('Missing replay target')
        slots = reference_slots(h.seed,target)
    pressure = np.zeros((B,H,W),dtype=int)
    selected = []
    if len(h.contacts) != len(demand) or (gradients is None and weights.gradient_j):
        raise ValueError('Incomplete contact inputs')
    for index,(c,m) in enumerate(zip(h.contacts,demand)):
        owner = c.i%B if arm=='B' else 0
        density = pressure[owner,c.v,c.u]/(SENSE+1)
        g = gradients[index] if gradients is not None else 0.
        # Reconstruct geometry from the depositing span, including descending passes.
        x0 = int(h.uv[c.i,0,0])
        d = abs((c.u+.5-x0+W/2)%W-W/2)/(W/2)
        t = (c.v+.5)/H
        if c.i//B%2:
            t = (H-c.v-.5)/H
        if slots is None:
            score = weights.joint_score(density,m,g,d,4*t*(1-t))
        else:
            error = t*slots[c.i][c.u][c.v] - d*(W/2)
            score = (weights.b_j + weights.beta_j*m + weights.gradient_j*abs(g)
                     + weights.error_j*error - weights.gamma_j*density)
        if score>0:
            selected.append(index)
            if arm!='A':
                for d in range(-SENSE,SENSE+1):
                    pressure[owner,c.v,(c.u+d)%W] += SENSE+1-abs(d)
    return selected


def linear_prefix(h, target, arm, w, log, audit):
    """Check all actual ranks. Alternatives share prefix, clock and pass quantile."""
    from .policy import reactive
    from .study import NEIGHBORS, OPPOSITE
    from .task import distance
    verify_history(h,arm,log)
    keys = [target, OPPOSITE[target], *NEIGHBORS[target]]
    rules = [reactive(k,w,seed=h.seed) for k in keys]
    free = noise = reach = rr_memory = rj_memory = rr_state = rj_state = 0
    rr = np.zeros(3,int)
    rj = np.zeros(3,int)
    dr = np.zeros(3)
    dj = np.zeros(3)
    for owner,lap,r,t,x,z,seen,opts,forced,pref,ranks,s in log:
        if len(opts)==1:
            reach += 1
            continue
        if forced:
            noise += 1
            continue
        free += 1
        span = lap*B+owner
        anchor = int(h.uv[span,0,0])
        ps = [sum((1-abs(x+.5*d-q)/(SENSE+1))**2 for q in seen) for d in opts]

        def evaluate(rule, memory=True, state=True):
            scores = []
            for d,p in zip(opts,ps):
                u = (x-(d<0))%W
                dist = distance(x+d,anchor)
                e = (r+1)/H*rule.slots[span][u][z]-dist
                bonus = ((w.drift_r+w.beta_r*rule.contrast[u][z])*(dist-distance(x,anchor))
                         + w.gradient_r*d*rule.gradient[u][z] - w.error_r*abs(e)*state)
                scores.append(round(-w.gamma_r*p*memory+w.b_r*(d==pref)+bonus,9))
            gap = scores[1]-scores[0]
            return (pref if gap==0 else (1 if gap>0 else -1)),gap

        pick,gap = evaluate(rules[0])
        if pick!=s or gap!=ranks[1][0]-ranks[0][0]:
            raise ValueError('Linear routing replay mismatch')
        rr_memory += evaluate(rules[0],memory=False)[0]!=s
        rr_state += evaluate(rules[0],state=False)[0]!=s
        for j,rule in enumerate(rules[1:]):
            alt,diff = evaluate(rule)
            rr[j] += alt!=s
            dr[j] += abs(diff-gap)
    if len(audit)!=len(h.contacts):
        raise ValueError('Incomplete joining log')
    for c,(_,_,density,_,base,taken) in zip(h.contacts,audit):
        d = distance(c.u+.5,int(h.uv[c.i,0,0]))
        for j,rule in enumerate(rules):
            e = c.a/(2*H)*rule.slots[c.i][c.u][c.v]-d
            args = (rule.contrast[c.u][c.v],rule.gradient[c.u][c.v])
            val = w.joint_score(density,*args,e)
            if j==0:
                if val!=base or (val>0)!=taken:
                    raise ValueError('Linear joining replay mismatch')
                rj_memory += (w.joint_score(0,*args,e)>0)!=taken
                rj_state += (w.joint_score(density,*args,0)>0)!=taken
            else:
                rj[j-1] += (val>0)!=taken
                dj[j-1] += abs(val-base)
    return [dict(target=target,alternate=k,arm=arm,factor='radius' if i==0 else 'pattern',
                 free=free,noise=noise,reach=reach,contacts=len(h.contacts),
                 rr_flips=rr[i],rj_flips=rj[i],rr_gap=dr[i],rj_gap=dj[i],
                 rr_memory=rr_memory,rj_memory=rj_memory,rr_state=rr_state,rj_state=rj_state)
            for i,k in enumerate(keys[1:])]
