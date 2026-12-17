"""Study I. Lengths in R, axial coordinates in steps, times in simulator units."""
from dataclasses import dataclass
from math import cos, pi, sin
from types import MappingProxyType

N, W, H = 12, 36, 24
STEP, WIDTH = .2, .08
SENSE, REACH = 4, 6
P_TURN, INERTIA, MOVE_COST = .12, .10, .5
SAMPLES = 12
Y = tuple(sin(x*2*pi/W) for x in range(W))
DEPTH = tuple(cos(x*2*pi/W) for x in range(W))
TARGETS = MappingProxyType({
    'diagonal': ((.45, .45, .25, .25), (.25, .45, .45, .25),
                 (.25, .45, .45, .25), (.25, .25, .45, .45)),
    'uniform': ((.35,)*4,)*4,
    'checkerboard': tuple(tuple(.45 if (i+j)%2 == 0 else .25
                                for j in range(4)) for i in range(4)),
})
PLATFORMS = ('fixed', 'mobile')
# Orthogonal route and joining switches. Location-only is an auxiliary control.
CELLS = (('Base', 'hybrid'), ('Base', 'local'), ('M', 'hybrid'),
         ('M', 'local'), ('M', 'map'))


@dataclass(frozen=True)
class Study:
    platform: str
    mode: str
    rule: str
    layout: str = 'diagonal'

    def __post_init__(self):
        if self.platform not in PLATFORMS or self.mode not in ('Base', 'M'):
            raise ValueError('Invalid platform or route observation')
        if self.rule not in ('hybrid', 'local', 'map', 'none', 'all', 'custom'):
            raise ValueError('Invalid clip policy')
        if self.layout not in TARGETS:
            raise ValueError('Invalid target')


def distance(a, b):
    return abs((a-b+W/2) % W - W/2)


def cell(x, direction):
    """Clockwise lower corner of a unit cell, including the 35/0 seam."""
    return (x - (direction < 0)) % W
