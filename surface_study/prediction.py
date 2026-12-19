"""Counterfactual labels and train-only fits for the joint-history baseline."""
from dataclasses import dataclass, replace
import random

import numpy as np

from .density import release
from .metrics import score as spatial_score
from .targets import TargetDistribution, targets
from .geometry import on_mold, walk, check_path, material_pressure
from .task import STREAMS, B, H, W, PASSES, distance
from . import policy


def route_extra(x,anchor,step,band,span,pref,seen,rule):
    """Four signed local features. Reflection exchanges the two endpoints."""
    left,right = (x-1)%W,x%W
    q = rule.slots[span]
    e_l = (step+1)/H*q[left][band]-distance(x-1,anchor)
    e_r = (step+1)/H*q[right][band]-distance(x+1,anchor)
    return (material_pressure(x-.5,seen)-material_pressure(x+.5,seen),
            abs(e_l)-abs(e_r), (rule.gradient[left][band]+rule.gradient[right][band])/2,
            pref*(e_l+e_r)/2)


def route(seed,platform,target,arm,weights,*,decide=None,audit=None):
    if decide is None or not isinstance(weights,policy.LinearWeights):
        return policy.route(seed,platform,target,arm,weights,decide=decide,audit=audit)
    if arm!='C':
        raise ValueError('PR requires full history')
    rule = policy.reactive(target,weights,seed=seed)
    def choose(i,p,r,x,band,anchor,home,pref,seen,default):
        core = policy.routing_features(x,band,r,p,anchor,home,pref,seen,rule.contrast)
        extra = route_extra(x,anchor,r,band,B*p+i,pref,seen,rule)
        return decide((i,p,r),core+extra,default)
    h = walk(seed,'periodic','M',platform=platform,passes=PASSES,pressure_bonus=rule,
             pressure_weight=weights.gamma_r,heading_weight=weights.b_r,choose=choose,audit=audit)
    check_path(h,platform,PASSES)
    return h


def join(h,target,arm,weights,*,decide=None,audit=None):
    callback = decide
    if decide is not None and isinstance(weights,policy.LinearWeights):
        slots = policy.reference_slots(h.seed,target)
        gradient = policy.fields(target)[1]
        def callback(index,core,default):
            c = h.contacts[index]
            error = c.a/(2*H)*slots[c.i][c.u][c.v]-core[5]
            return decide(index,core+(error,abs(gradient[c.u][c.v])),default)
    return policy.join(h,target,arm,weights,decide=callback,audit=audit)


@dataclass(frozen=True)
class Policy:
    weights: tuple
    intercept: float
    threshold: float

    def predict(self,x):
        if len(x)!=len(self.weights):
            raise ValueError('Wrong feature dimension')
        return self.intercept+sum(w*v for w,v in zip(self.weights,x))

    def act(self,x,default,first,second):
        y = self.predict(x)
        return default if abs(y)<=self.threshold else (first if y<0 else second)


def ridge(x,y,penalty):
    center,scale = x.mean(0),x.std(0)
    scale[scale<1e-12] = 1.
    z = (x-center)/scale
    # Compute the small Gram matrix directly. Check the solution independently in audit.
    gram = np.einsum('ni,nj->ij',z,z)/len(x)
    rhs = np.einsum('ni,n->i',z,y-y.mean())/len(x)
    slopes = np.linalg.solve(gram+penalty*np.eye(x.shape[1]),rhs)
    if not np.isfinite(slopes).all():
        raise FloatingPointError('Invalid ridge coefficients')
    weights = slopes/scale
    return Policy(tuple(weights.tolist()),float(y.mean()-np.dot(center,weights)),0.)


def score(h, target, ids):
    design = target if isinstance(target, TargetDistribution) else targets()[target]
    material = release(h, on_mold(h, 'cylinder'), ids)
    return spatial_score(material, {'current': design})['current']


SAMPLES_PER_PATH = {'PR': 1, 'PJ': 4}


def labels(seed, platform, target, weights):
    """Change one action on C3. Recompute every affected downstream decision."""
    routing, joining = [], []

    def log(events):
        def record(key, features, default):
            events.append((key, features, default))
            return default
        return record

    h = route(seed, platform, target, 'C', weights, decide=log(routing))
    ids = join(h, target, 'C', weights, decide=log(joining))
    base = score(h, target, ids)
    result = []
    for kind, events in (('PR', routing), ('PJ', joining)):
        count = SAMPLES_PER_PATH[kind]
        rng = random.Random(STREAMS[kind+'_sample']+seed)
        for key, features, default in rng.sample(events, min(count, len(events))):
            hits = []

            def intervene(address, obs, action):
                if address != key:
                    return action
                if action != default or features != obs:
                    raise ArithmeticError('Counterfactual prefix changed')
                hits.append(address)
                return -action if kind == 'PR' else not action

            if kind == 'PR':
                other = route(seed, platform, target, 'C', weights, decide=intervene)
                if not np.array_equal(h.times, other.times):
                    raise ArithmeticError('Counterfactual clock changed')
                picked = join(other, target, 'C', weights)
                first = default == -1
            else:
                other = h
                picked = join(h, target, 'C', weights, decide=intervene)
                first = default
            if hits != [key]:
                raise ArithmeticError('Expected exactly one forced decision')
            alt = score(other, target, picked)
            delta = base-alt if first else alt-base
            result.append(dict(seed=seed, platform=platform, target=target, kind=kind,
                               key=key, features=features, first=bool(first), baseline=base,
                               alternative=alt, delta=delta))
    return result


def fit(rows, kind, penalty=.1):
    samples = [r for r in rows if r['kind'] == kind]
    if kind not in ('PR', 'PJ') or not samples or penalty <= 0:
        raise ValueError('Expected labeled decisions and positive ridge penalty')
    x = np.asarray([r['features'] for r in samples], dtype=float)
    y = np.asarray([r['delta'] for r in samples], dtype=float)
    if kind == 'PR':
        # Features reverse sign under reflection. Delta(left,right) must do the same.
        x, y = np.vstack((x,-x)), np.concatenate((y,-y))
    model = ridge(x, y, penalty)
    if kind == 'PR':
        model = replace(model, intercept=0.)
    return model


def predict_route(model, counters=None):
    def choose(address, features, default):
        move = model.act(features, default, -1, 1)
        if counters is not None:
            key = (address[1]//4, default)
            counts = counters.setdefault(key, [0,0])
            counts[0] += 1
            counts[1] += int(move != default)
        return move
    return choose


def predict_join(model):
    def choose(index, features, default):
        return model.act(features, default, True, False)
    return choose


def random_intervention(seed, rates):
    """Assign independent uniforms by decision address, even after paths diverge."""
    def choose(address, features, default):
        i, lap, step = address
        address_seed = STREAMS['intervention'].format(seed=seed, i=i, lap=lap, step=step)
        u = random.Random(address_seed).random()
        return -default if u < rates[lap//4, default] else default
    return choose
