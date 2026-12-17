"""Decisions have no access to the event queue, robot IDs or release evaluator."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Tuple
import numpy as np
from .task import H, W, WIDTH, Y, INERTIA, PLATFORMS


@dataclass(frozen=True)
class Option:
    direction: int
    load: int  # committed count, including unfinished passes on the same edge


@dataclass(frozen=True)
class Observation:
    x: int
    preferred: int
    forced: bool
    demand: Tuple[float, ...]  # one axial band only
    seen: Tuple[Tuple[int, int], ...]  # (start slot, sign), no identity
    options: Tuple[Option, ...]  # reachable actions only


@dataclass(frozen=True)
class Location:
    z: float
    q: int


@dataclass(frozen=True)
class LocalContact(Location):
    home: int
    direction: int


@dataclass(frozen=True)
class PartnerContact:
    new_partner: bool
    own_gap: float
    partner_gap: float


@lru_cache(None)
def trace(x, s):
    a, b = Y[x], Y[(x+s) % W]
    return tuple(round(a+(b-a)*f, 10) for f in (.125, .375, .625, .875))


@lru_cache(maxsize=32768)
def gain(x, direction, seen, demand):
    """Four on-mold samples. Visible strips affect both deficit and new width."""
    total = 0.
    for k, y in enumerate(trace(x, direction)):
        lo, hi = max(-1., y-WIDTH/2), min(1., y+WIDTH/2)
        j = max(0, min(3, math.floor(2*(y+1))))
        left = last = -1+j/2
        occupied = 0.
        for v in sorted(trace(a, b)[k] for a, b in seen):
            if v <= y:
                lo = max(lo, v+WIDTH/2)
            else:
                hi = min(hi, v-WIDTH/2)
            right = min(left+.5, v+WIDTH/2)
            occupied += max(0., right-max(last, v-WIDTH/2))
            last = max(last, right)
        total += max(0., demand[j]-2*occupied)*max(0., hi-lo)/WIDTH
    return round(total/4, 9)


def choose(obs):
    def rank(option):
        pref = option.direction == obs.preferred
        score = 0. if obs.forced else round(
            gain(obs.x, option.direction, obs.seen, obs.demand)+INERTIA*pref, 9)
        return -option.load, score, pref
    return max(obs.options, key=rank).direction


def hybrid(obs):
    return obs.new_partner or (min(obs.own_gap, obs.partner_gap) >= 2 and
                               max(obs.own_gap, obs.partner_gap) >= 3)


@lru_cache(None)
def weights(platform, rule):
    if platform not in PLATFORMS or rule not in ('map', 'local'):
        raise ValueError('Unknown V7 predictor')
    file = Path(__file__).resolve().parents[1]/'reference'/'clip_model.npz'
    with np.load(file, allow_pickle=False) as archive:
        coef = archive[platform+'_'+rule]
    coef.setflags(write=False)
    return coef


@lru_cache(maxsize=16384)
def predict(platform, obs):
    """Frozen V7 ridge estimate of MAE(skip) minus MAE(join), in pp."""
    a = (obs.q+.5)*2*np.pi/W
    theta = np.array([1., np.sin(a), np.cos(a), np.sin(2*a), np.cos(2*a),
                      np.sin(3*a), np.cos(3*a), np.sin(4*a), np.cos(4*a)])
    h = np.maximum(0., 1.-np.abs(5*(obs.z/H)-np.arange(6)))
    x = np.multiply.outer(theta, h)
    if type(obs) is Location:
        return float(np.dot(weights(platform, 'map'), x.ravel()))
    if type(obs) is not LocalContact:
        raise TypeError('Expected local contact or crossing location')
    rel = (obs.home-obs.q-.5)*2*np.pi/W
    state = [1., obs.direction, np.cos(rel), np.sin(rel), np.cos(2*rel),
             np.sin(2*rel), obs.direction*np.sin(rel)]
    return float(np.dot(weights(platform, 'local'), np.multiply.outer(x, state).ravel()))
