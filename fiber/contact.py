"""Immutable, causal input at a completed crossing. No IDs, time or future edges."""
from dataclasses import dataclass
from typing import Optional, Tuple
from .task import SENSE, W, Y, H


@dataclass(frozen=True)
class Snapshot:
    z: float
    q: int
    home: int
    direction: int
    gap: float
    # Offsets relative to the crossing, excluding the compulsory partner.
    neighbors: Optional[Tuple[Tuple[int, int], ...]]
    joined: Optional[Tuple[int, ...]]
    # Center, left, right, previous and next panel. Replicate at the boundary.
    demand: Tuple[float, ...]


def snapshot(mode, u, q, home, s, anchors, placed, partner, joints, target):
    def offset(w):
        return (w-q+W//2) % W-W//2
    if mode == 'M':
        other = tuple(sorted({(offset(w), d) for _, d, w, j in placed
                              if j != partner and abs(offset(w)) <= SENSE}))
        clips = tuple(sorted({offset(w) for w in joints if abs(offset(w)) <= SENSE}))
    else:
        other = clips = None
    a = int(u)//(H//4)
    y = (Y[q]+Y[(q+1) % W])/2
    b = max(0, min(3, int(2*(y+1))))
    row = target[a]
    demand = (row[b], row[max(0, b-1)], row[min(3, b+1)],
              target[max(0, a-1)][b], target[min(3, a+1)][b])
    return Snapshot(u, q, home, s, min(abs(u-v) for v in anchors), other, clips, demand)
