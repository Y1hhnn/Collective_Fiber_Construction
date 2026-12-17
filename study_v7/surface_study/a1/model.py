"""Point-agent cylinder policies. Motion is independent of the clip decisions in A1."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from fiber.task import W, H, REACH, PLATFORMS, distance
from ..geometry import B, on_mold, walk
from ..joining_rate import select
from ..joining_validation import TARGETS, targets, evaluate

PASSES = (4, 8, 12, 16, 20)
RATE = 0.30
MASKS = ('Base', 'MaskOld', 'M')
CONDITIONS = {
    'Base': ('Base', 'pressure', 'none'),
    'A': ('MaskOld', 'pressure', 'random'),
    'B': ('M', 'pressure', 'random'),
    'A_nojoin': ('MaskOld', 'pressure', 'none'),
    'B_nojoin': ('M', 'pressure', 'none'),
    'M_RJ': ('M', 'pressure', 'RJ'),
    'C_nojoin': ('M', 'RR', 'none'),
    'C_random': ('M', 'RR', 'random'),
    'C': ('M', 'RR', 'RJ'),
}


@dataclass(frozen=True)
class ReactiveRouting:
    """Local inner-share contrast times change in distance from the current span start."""
    contrast: tuple
    gain: float

    def __call__(self, anchor, slot, band, direction):
        u = (slot - (direction < 0)) % W
        sign = self.contrast[u // (W//4)][band // (H//4)]
        return self.gain * sign * (distance(slot + direction, anchor) - distance(slot, anchor))


def reactive(target, gain):
    if not isfinite(gain) or gain < 0:
        raise ValueError('RR requires a finite nonnegative gain')
    j = TARGETS.index(target)
    # Only the single candidate sector and strip are looked up online.
    signed = np.sign(targets()[j, 0]-targets()[0, 0]).astype(int)
    return ReactiveRouting(tuple(map(tuple, signed.tolist())), gain)


def route(seed, platform, mode, *, passes=12, target=None, gain=0., audit=None):
    if mode not in MASKS or platform not in PLATFORMS or passes not in PASSES or type(passes) is not int:
        raise ValueError('Invalid observation, platform or pass count')
    if target is None and gain != 0:
        raise ValueError('Target-blind routing cannot have a target gain')
    if target is not None and mode != 'M':
        raise ValueError('RR requires full local material observations')
    return walk(seed, 'periodic', mode, passes=passes, platform=platform,
                bonus=None if target is None else reactive(target, gain), audit=audit)


def clip_ids(h, rule, target=None):
    # Contacts record only earlier completed traces. Their random stream and
    # localized rule can be replayed after the walk because joins do not feed back.
    if rule == 'none':
        return []
    if rule == 'random':
        return select(h, RATE)
    if rule == 'RJ':
        return select(h, RATE, TARGETS.index(target))
    raise ValueError('Unknown clip rule')


def performance(fields):
    """Three normalized fields, ordered as TARGETS. Output TV per target, mean and swap."""
    if isinstance(fields, dict):
        fields = [fields[k] for k in TARGETS]
    fields = np.asarray(fields)
    if (fields.shape != (3,2,4,4) or not np.isfinite(fields).all()
            or np.min(fields) < 0 or not np.allclose(fields.sum((1,2,3)), 1, rtol=0, atol=1e-9)):
        raise ValueError('Need one normalized 32-cell field for each of the three targets')
    errors = 50*np.abs(fields[:, None] - targets()[None]).sum(axis=(2,3,4))
    correct = np.diag(errors)
    swap = ((errors[1,2]-correct[1]) + (errors[2,1]-correct[2]))/2
    return dict(zip(TARGETS, correct), tv=correct.mean(), swap=swap)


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


def simulate(seed, platform, condition, target, *, gain, passes=12, audit=None):
    """Reproducible single-target run. Returns trajectory, clip indices and material shares."""
    mode, routing, rule = CONDITIONS[condition]
    TARGETS.index(target)
    kwargs = dict(target=target, gain=gain) if routing=='RR' else {}
    h = route(seed, platform, mode, passes=passes, audit=audit, **kwargs)
    check_path(h,platform,passes)
    ids = clip_ids(h, rule, target)
    _, field = evaluate(h, on_mold(h,'cylinder'), ids)
    return h, ids, field
