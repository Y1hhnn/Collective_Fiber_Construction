"""Conditional laws of normalized material radius at a prescribed angle and height."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.special import betaincinv
from scipy.stats import beta

TAU = 2 * np.pi
TURNS = {'uniform': 0, 'single_helix': 1, 'two_turn_helix': 2}
CONFIG = Path(__file__).parent / 'config' / 'targets.json'


def envelope(h):
    h = np.asarray(h, float)
    if not np.all(np.isfinite(h) & (h >= 0) & (h <= 1)):
        raise ValueError('Height must be in [0,1] from the lower ring')
    return 4 * h * (1 - h)


def basis(theta, h, turns, phase=0.):
    theta, h = np.broadcast_arrays(theta, h)
    if not np.isfinite(theta).all():
        raise ValueError('Nonfinite azimuth')
    return np.sin(theta - TAU * turns * h + phase) if turns else np.zeros_like(theta, float)


@dataclass(frozen=True, init=False)
class TargetDistribution:
    m: float
    sigma: float
    amplitude: float
    pattern: str
    phase: float

    def __init__(self, mean_radius, radial_spread, amplitude, pattern, phase=0.):
        if pattern not in TURNS or not np.isfinite([mean_radius, radial_spread, amplitude, phase]).all():
            raise ValueError('Invalid pattern or parameters')
        if amplitude < 0 or radial_spread <= 0:
            raise ValueError('Nonnegative amplitude and positive local spread required')
        a = float(amplitude) if TURNS[pattern] else 0.
        # With d = 1 - m + A F the variance bound is sigma² < d/w - d².
        # Its minimum is at w=1 and one of the two extrema of F.
        for b in (mean_radius - a, mean_radius + a):
            if not 0 < b < 1 or radial_spread**2 >= b * (1-b):
                raise ValueError('Invalid Beta moments for at least one coordinate')
        for key, value in [('m', float(mean_radius)), ('sigma', float(radial_spread)),
                           ('amplitude', a), ('pattern', pattern), ('phase', float(phase))]:
            object.__setattr__(self, key, value)

    def parameters(self):
        return dict(mean_radius=self.m, radial_spread=self.sigma, amplitude=self.amplitude,
                    pattern=self.pattern, phase=self.phase)

    def mean_radius(self, theta, h):
        return 1 - envelope(h) * (1 - self.m + self.amplitude * basis(theta, h, TURNS[self.pattern], self.phase))

    def radial_std(self, theta, h):
        return np.broadcast_arrays(theta, envelope(h) * self.sigma)[1]

    def pooled_std(self, h):
        """Standard deviation over a whole section with uniform azimuthal mass."""
        return envelope(h) * np.sqrt(self.sigma**2 + self.amplitude**2/2)

    def local_features(self, theta, h):
        n = TURNS[self.pattern]
        mean = self.mean_radius(theta, h)
        grad = -self.amplitude * envelope(h) * np.cos(np.asarray(theta)-TAU*n*np.asarray(h)+self.phase)
        return dict(mean=mean, std=self.radial_std(theta, h), angular_gradient=grad)

    def shapes(self, theta, h):
        mean, std = self.mean_radius(theta, h), self.radial_std(theta, h)
        if np.any(std <= 0):
            raise ValueError('Anchor rings are point masses at u=1')
        k = mean * (1-mean) / std**2 - 1
        return mean*k, (1-mean)*k

    def pdf(self, r, theta, h):
        """Conditional density with respect to du, u=r/R. The argument is normalized."""
        return beta.pdf(r, *self.shapes(theta, h))

    def volume_density(self, r, theta, h):
        """Per unit normalized volume u du dtheta dh. Axis values are not pointwise defined."""
        if np.any(np.asarray(r) <= 0):
            raise ValueError('Integrate a cell around the axis')
        return self.pdf(r, theta, h) / (TAU * np.asarray(r))

    def quantile(self, q, theta, h):
        q, theta, h = np.broadcast_arrays(q, theta, h)
        if not np.all(np.isfinite(q) & (q >= 0) & (q <= 1)):
            raise ValueError('Invalid quantile')
        free = envelope(h) > 0
        a, b = self.shapes(theta, np.where(free, h, .5))
        return np.where(free, betaincinv(a, b, q), 1.)

    def sample(self, n, seed=0):
        """Equal-mass points with columns (u, theta, h), theta in radians."""
        rng = np.random.default_rng(seed)
        theta, h = rng.uniform(0, TAU, n), rng.random(n)
        return np.column_stack((self.quantile(rng.random(n), theta, h), theta, h))


def targets(path=CONFIG):
    spec = json.loads(Path(path).read_text())
    return {k: TargetDistribution(**v) for k, v in spec['targets'].items()}
