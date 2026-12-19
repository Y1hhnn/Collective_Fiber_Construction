"""Offline feasibility probes. Each rule sees deposited traces and the local mold coordinate."""
from dataclasses import dataclass
from itertools import product
import math
import numpy as np

from .density import release
from .metrics import amplitude
from .geometry import check_path, on_mold, walk
from .task import H, W, PASSES, distance
from .controls import coins
from .targets import TAU, envelope

# Material pressure, distance-from-start gain, heading preference.
ROUTES = {'heading': (0., 0., .2), 'repel': (.5, 0., .2), 'attract': (-.5, 0., .2),
          'low_inertia': (.5, 0., .05), 'away': (.5, .2, .2), 'toward': (.5, -.2, .2)}
PERCENT = (*range(0, 51, 5), 60, 70, 80, 90, 100)
HEIGHTS = (np.arange(H)+.5)/H
STATS = ('m', 'spread', 'profile_m', 'profile_s', 'amp1', 'amp2', 'crossings', 'joints')


@dataclass(frozen=True)
class Probe:
    route: str
    pct: int
    turns: int = 0
    modulation: int = 0
    steering: float = 0.

    def reverse(self):
        return Probe(self.route, self.pct, self.turns, -self.modulation, -self.steering)


def settings():
    uniform = [Probe(name, p) for name, p in product(ROUTES, PERCENT)]
    pairs = []
    for n, route in product((1, 2), ('heading', 'repel', 'low_inertia', 'away', 'attract')):
        for p in (10, 20, 30, 40, 50, 70, 90):
            # Peak amplitude is chosen so all probabilities stay in [0,1].
            high = min(p, 100-p)
            for gain, delta in ((0., high), (0., high//2), (.15, high), (.15, -high)):
                q = Probe(route, p, n, delta, gain)
                pairs.extend([q, q.reverse()])
    return uniform+pairs


def build(seed, platform, probe, cache):
    """Replay an entire release. Reuse only paths with identical routing inputs."""
    key = (seed, platform, probe.route, probe.turns if probe.steering else 0, probe.steering)
    if key not in cache:
        pressure, gain, inertia = ROUTES[probe.route]

        def steer(anchor, slot, band, direction):
            theta = TAU * ((slot+.5*direction) % W)/W
            t = (band+.5)/H
            wave = math.sin(theta - TAU*probe.turns*t)
            return (gain + probe.steering*wave) * (distance(slot+direction, anchor)-distance(slot, anchor))

        h = walk(seed, 'periodic', 'M', passes=PASSES, platform=platform, bonus=steer,
                 pressure_weight=pressure, heading_weight=inertia)
        check_path(h, platform, PASSES)
        angle = np.array([(c.u+.5)*TAU/W for c in h.contacts])
        height = np.array([(c.v+.5)/H for c in h.contacts])
        u = coins(h)
        cache[key] = h, on_mold(h, 'cylinder'), u, angle, height
    h, mold, u, angle, height = cache[key]
    probability = np.clip((probe.pct+probe.modulation*np.sin(angle-TAU*probe.turns*height))/100, 0., 1.)
    ids = np.flatnonzero(u < probability).tolist()
    return release(h, mold, ids), len(h.contacts), len(ids)


def stats(material, crossings, joints):
    mid = np.linalg.norm(material.sections([.5])[0], axis=-1)
    xy = material.sections(HEIGHTS)
    r = np.linalg.norm(xy, axis=-1)
    w = envelope(HEIGHTS)
    return [mid.mean(), mid.std(), np.mean(abs(r.mean(1) - (1-w*(1-mid.mean())))),
            np.mean(abs(r.std(1) - w*mid.std())), amplitude(xy, HEIGHTS, 1),
            amplitude(xy, HEIGHTS, 2), crossings, joints]


def scan(job):
    seed, platform = job
    cache = {}
    return np.array([stats(*build(seed, platform, p, cache)) for p in settings()])
