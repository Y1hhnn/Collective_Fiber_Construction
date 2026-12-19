"""Local decision rules. The joint field records confirmed installations only."""
from collections import Counter
from dataclasses import dataclass, astuple
from functools import lru_cache
from math import copysign, isfinite

import numpy as np

from .targets import TargetDistribution, TAU, targets, envelope
from scipy.special import betaincinv
from .geometry import check_path, walk
from .task import B, H, W, SENSE, distance, PASSES

DEFAULT_PAIR = tuple(sorted({q.m for q in targets().values()}))
MODES = {'A': 'Base', 'B': 'SelfHistory', 'C': 'M'}


@dataclass(frozen=True)
class Weights:
    """Defaults are for interface tests. Load all coefficients for a frozen policy."""
    gamma_r: float = 1.
    beta_r: float = .10
    b_r: float = .10
    gamma_j: float = 1.
    beta_j: float = .50
    b_j: float = .25

    gradient_r: float = 0.
    interact_r: float = 0.
    gradient_j: float = 0.
    interact_j: float = 0.
    drift_r: float = 0.
    anchor_j: float = 0.
    progress_j: float = 0.

    def __post_init__(self):
        if not all(map(isfinite, astuple(self))):
            raise ValueError('Weights must be finite')

    def joint_score(self, density, demand, gradient, displacement, progress):
        return (self.b_j + self.beta_j*demand + self.gradient_j*abs(gradient)
                - (self.gamma_j-self.interact_j*demand)*density
                + self.anchor_j*displacement + self.progress_j*progress)


QUANTILE_OFFSET = 12_500_000


@dataclass(frozen=True)
class LinearWeights:
    """Slot-based linear progress controller. Coefficients are explicit, without defaults."""
    gamma_r: float
    beta_r: float
    b_r: float
    gradient_r: float
    error_r: float
    drift_r: float
    b_j: float
    beta_j: float
    gradient_j: float
    error_j: float
    gamma_j: float

    def __post_init__(self):
        if not all(map(isfinite, astuple(self))):
            raise ValueError('Weights must be finite')

    def joint_score(self, density, demand, gradient, error):
        return (self.b_j + self.beta_j*demand + self.gradient_j*abs(gradient)
                + self.error_j*error - self.gamma_j*density)


@lru_cache(maxsize=12)
def _phase(target):
    # Evaluate at band midpoints, so the envelope is strictly positive.
    spec = target if isinstance(target, TargetDistribution) else targets()[target]
    angles = TAU*(np.arange(W)+.5)/W
    heights = (np.arange(H)+.5)/H
    mu = spec.mean_radius(angles[:,None], heights)
    local = 1 - (1-mu)/envelope(heights)
    u, index = np.unique(np.round(local,13), return_inverse=True)
    concentration = u*(1-u)/spec.sigma**2-1
    return index.reshape(local.shape), u*concentration, (1-u)*concentration


@lru_cache(maxsize=12)
def reference_slots(seed, target):
    """One paired quantile per robot/pass. Only the queried local phase enters a score."""
    index, a, b = _phase(target)
    q = np.random.Generator(np.random.PCG64(seed+QUANTILE_OFFSET)).random(B*PASSES)
    arc = (W/TAU)*(2*np.arccos(betaincinv(a,b,q[:,None])))
    return arc[:,index].tolist()


@dataclass(frozen=True)
class ReactiveRouting:
    """Continuous contraction demand at the midpoint of each admissible motion."""
    contrast: tuple
    gradient: tuple
    weights: object
    slots: object = None

    def __call__(self, anchor, slot, band, direction, pressure=0., step=None, span=None):
        u = (slot - (direction < 0)) % W
        demand = self.contrast[u][band]
        change = distance(slot + direction, anchor) - distance(slot, anchor)
        w = self.weights
        if self.slots is not None:
            ref = (step+1)/H * self.slots[span][u][band]
            return ((w.drift_r + w.beta_r*demand)*change
                    + w.gradient_r*direction*self.gradient[u][band]
                    - w.error_r*abs(ref-distance(slot+direction,anchor)))
        return ((w.drift_r + w.beta_r*demand)*change
                + w.gradient_r*direction*self.gradient[u][band]
                + w.interact_r*demand*pressure)


@lru_cache(maxsize=32)
def fields(target, radial_pair=None):
    """Dimensionless contraction relative to the central profile and angular slope."""
    spec = target if isinstance(target, TargetDistribution) else targets()[target]
    theta = TAU*(np.arange(W)+.5)/W
    height = (np.arange(H)+.5)/H
    local = spec.local_features(theta[:, None], height)
    low,high = DEFAULT_PAIR if radial_pair is None else radial_pair
    if not 0 < low < high < 1:
        raise ValueError('Require two ordered radial means')
    center,half_gap = 1-(low+high)/2,(high-low)/2
    d = (1.-local['mean']-center*envelope(height))/half_gap
    g = -local['angular_gradient']/.04
    return tuple(tuple(map(tuple, a.tolist())) for a in (d, g))


def demand_map(target):
    return fields(target)[0]


def reactive(target, weights, radial_pair=None, *, seed=None):
    slots = None
    if isinstance(weights, LinearWeights):
        if seed is None:
            raise ValueError('A paired seed is required for the linear reference')
        slots = reference_slots(seed,target)
    return ReactiveRouting(*fields(target,radial_pair), weights, slots)


def offset(x, origin):
    return (x-origin+W//2)%W-W//2


def steer(slot, band, step, lap, anchor, home, pref, seen, field_map):
    """Candidate-local demand, own state, and positions of completed traces."""
    a = offset(slot,anchor)
    h = offset(slot,home)
    t = step/H
    end = float(band < 6 or band >= 18)
    left = field_map[(slot-1)%W][band]
    right = field_map[slot%W][band]
    grad = right-left
    level = (left+right)/2
    balance = sum(1 if q>slot else -1 for q in seen)
    side = sum(int(2*(q-slot)) for q in seen)
    local = seen.count(slot+.5)-seen.count(slot-.5)
    turn = 0 if a==0 else copysign(1,a)
    edge = grad * abs(a)
    # Terms odd under reversal encourage left/right symmetry.
    return (a,h,pref,turn,edge,balance,side,local,grad,level*turn,level*a,
            level*balance,level*edge,t*a,t*turn,t*pref,t*balance,lap*a,lap*balance,
            end*a,end*balance,len(seen)*a,len(seen)*pref,a*abs(a),edge*abs(a),
            grad*t,grad*len(seen),pref*abs(a),balance*abs(a),turn*abs(h))


def routing_features(x, band, r, lap, anchor, home, pref, seen, field_map):
    """Project the local feature vector onto its odd part under left/right reflection."""
    v = (-x) % W
    a = steer(x, band, r, lap, anchor, home, pref, seen, field_map)
    b = steer(v, band, r, lap, (-anchor) % W, (-home) % W, -pref,
              tuple(v+x-q for q in seen), field_map[::-1])
    return tuple((left-right)/2 for left, right in zip(a, b))


def route(seed, platform, target, arm, weights, *, decide=None, audit=None, feedback=None, radial_pair=None):
    """An optional Study II callback sees only a free binary RR decision."""
    rule = reactive(target, weights, radial_pair, seed=seed)
    field_map = rule.contrast
    choose = None
    if decide is not None:
        if arm != 'C':
            raise ValueError('Prediction and random interventions require Full History')

        def choose(i, p, r, x, band, anchor, home, pref, seen, default):
            features = routing_features(x, band, r, p, anchor, home, pref, seen, field_map)
            return decide((i,p,r), features, default)

    h = walk(seed, 'periodic', MODES[arm], platform=platform, passes=PASSES, pressure_bonus=rule,
             pressure_weight=weights.gamma_r, heading_weight=weights.b_r,
             choose=choose, audit=audit, feedback=feedback)
    check_path(h, platform, PASSES)
    return h


class JointField:
    """One field per replay. The arriving robot installs the joint."""
    def __init__(self, arm):
        if arm not in MODES:
            raise ValueError('Unknown joint observation')
        self.arm = arm
        self.history = Counter()

    def density(self, owner, u, v):
        if self.arm == 'A':
            return 0.
        key = owner if self.arm == 'B' else None
        return sum((SENSE+1-abs(d))*self.history[key, (u+d) % W, v]
                   for d in range(-SENSE, SENSE+1))/(SENSE+1)

    def install(self, owner, u, v):
        if self.arm != 'A':
            self.history[owner if self.arm == 'B' else None, u, v] += 1


def joint_state(c, anchor):
    """Own position at the crossing, independent of the material observation mask."""
    t = c.a/(2*H)
    return distance(c.u+.5, anchor)/(W/2), 4*t*(1-t)


def joint_features(c, anchor, density, demand, score):
    """No partner history, future segment, previous experiment or released state."""
    d = distance(c.u+.5, anchor)
    r = c.a/(2*H)
    lap = (c.i//B)/PASSES
    end = abs((c.v+.5)/H-.5)
    return (density, demand, score, r, lap, d, end, density*density, abs(demand),
            demand*density, demand*d, demand*end, density*d, density*lap, density*end,
            d*d, end*d, r*d, r*density)


def join(h, target, arm, weights, *, decide=None, audit=None, radial_pair=None):
    """Every call starts empty and replays contacts in the engine's stable arrival order."""
    if decide is not None and arm != 'C':
        raise ValueError('Predictive joining requires Full History')
    field_map, gradient = fields(target,radial_pair)
    slots = reference_slots(h.seed,target) if isinstance(weights,LinearWeights) else None
    field = JointField(arm)
    selected = []
    anchors = h.uv[:,0,0].tolist()
    for index, c in enumerate(h.contacts):
        if index and c.time < h.contacts[index-1].time:
            raise ValueError('Contacts must be in arrival order')
        owner = c.i % B
        demand = field_map[c.u][c.v]
        density = field.density(owner, c.u, c.v)
        if slots is None:
            state = joint_state(c, anchors[c.i])
        else:
            ref = c.a/(2*H)*slots[c.i][c.u][c.v]
            state = (ref-distance(c.u+.5,anchors[c.i]),)
        score = weights.joint_score(density, demand, gradient[c.u][c.v], *state)
        choice = score > 0
        if decide is not None:
            features = joint_features(c, int(h.uv[c.i,0,0]), density, demand, score)
            choice = decide(index, features, choice)
        if audit is not None:
            audit.append((index, owner, density, demand, score, choice))
        if choice:
            selected.append(index)
            field.install(owner, c.u, c.v)
    return selected
