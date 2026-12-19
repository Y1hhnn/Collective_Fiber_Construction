"""Height-conditioned 2-D sliced W1, in units of the cylinder radius R."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .targets import TAU, TURNS, envelope


@dataclass(frozen=True)
class Resolution:
    heights: int = 24
    directions: int = 16
    angles: int = 48
    quantiles: int = 16

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in vars(self).values()):
            raise ValueError('Positive integer quadrature sizes required')

    @property
    def h(self):
        return (np.arange(self.heights)+.5)/self.heights

    @property
    def axes(self):
        a = np.pi*np.arange(self.directions)/self.directions
        return np.array([np.cos(a), np.sin(a)])


DEFAULT = Resolution()


def projected(xy, grid):
    if xy.ndim != 3 or xy.shape[0] != grid.heights or xy.shape[2] != 2 or not xy.shape[1]:
        raise ValueError('Expected equally weighted points per height')
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite cross section')
    x = np.einsum("hni,id->hdn", xy, grid.axes, order="C")
    x.sort(axis=2)
    return x


@lru_cache(maxsize=64)
def reference(target, grid=DEFAULT):
    """Cache sorted projections of deterministic angle × Beta-quantile nodes."""
    theta = TAU*(np.arange(grid.angles)+.5)/grid.angles
    q = (np.arange(grid.quantiles)+.5)/grid.quantiles
    r = target.quantile(q, theta[None, :, None], grid.h[:, None, None])
    xy = (r[..., None]*np.stack([np.cos(theta), np.sin(theta)], axis=1)[None, :, None])
    out = projected(xy.reshape(grid.heights, -1, 2), grid)
    out.flags.writeable = False
    return out


def distance(left, right):
    """Integrate |F^-1-G^-1| exactly for two discrete uniformly weighted rules."""
    if left.shape[:2] != right.shape[:2]:
        raise ValueError('Use identical heights and projection directions')
    if left.shape[2] > right.shape[2]:
        left, right = right, left
    n, k = left.shape[2], right.shape[2]
    if k % n == 0:
        return float(np.abs(right.reshape(*left.shape, k//n)-left[..., None]).mean())
    # Split the probability interval at jumps of either empirical quantile.
    edges = np.union1d(np.arange(n+1)*k, np.arange(k+1)*n)
    u = edges[:-1]
    d = np.abs(left[..., u//k]-right[..., u//n])
    return float((d * (np.diff(edges)/(n*k))).sum(axis=-1).mean())


def target_distance(a, b, grid=DEFAULT):
    return distance(reference(a, grid), reference(b, grid))


def score(material, targets, grid=DEFAULT):
    proj = projected(material.sections(grid.h), grid)
    return {key: distance(proj, reference(t, grid)) for key, t in targets.items()}


def amplitude(xy, h, n, phase=0.):
    """Signed amplitude of the radius harmonic after removing each section's mean."""
    r = np.hypot(xy[:, :, 0], xy[:, :, 1])
    theta = np.arctan2(xy[:, :, 1], xy[:, :, 0])
    f = envelope(h)[:, None]*np.sin(theta-TAU*n*h[:, None]+phase)
    f -= f.mean(axis=1, keepdims=True)
    denom = (f*f).sum()
    if denom < 1.e-10:
        raise ValueError('Cannot identify harmonic from observed directions')
    return -(r*f).sum()/denom


def diagnostics(material, target, grid=DEFAULT):
    h = grid.h
    xy = material.sections(h)
    r = np.hypot(xy[..., 0], xy[..., 1])
    mean = 1-envelope(h)*(1-target.m)
    n = TURNS[target.pattern]
    # Report the pooled section spread, not the std conditional on azimuth.
    mid = np.linalg.norm(material.sections(.5)[0], axis=1)
    return dict(m=mid.mean(), spread=mid.std(), radius_mae=abs(r.mean(1)-mean).mean(),
                spread_mae=abs(r.std(1)-target.pooled_std(h)).mean(),
                pattern_error=abs(amplitude(xy, h, n, target.phase)-target.amplitude) if n else
                np.hypot(amplitude(xy, h, 1), amplitude(xy, h, 2)))


def swap_penalty(aa, ab, ba, bb):
    """Scores of builds A, B on designs A, B. Positive means intended assignment wins."""
    return (ab+ba-aa-bb)/2
