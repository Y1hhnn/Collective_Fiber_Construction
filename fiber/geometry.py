"""Offline V7 form finding and orthographic projection. No controller imports this module."""
from functools import lru_cache
import numpy as np
from .task import N, H, Y, DEPTH, WIDTH, TARGETS, SAMPLES


def mold(h):
    slots = np.asarray(h['paths'])
    if slots.shape != (N, H+1):
        raise ValueError('Expected complete paths')
    return np.stack((np.array(Y)[slots], np.array(DEPTH)[slots]), axis=-1)


def release(h, edges=None):
    """Piecewise-line equilibrium in (y, depth) at half-steps with fixed end rings.

    All joins at one (axial half-step, cell) share one node, as in V7.
    Each fiber span pulls with weight 1 / axial span. This is geometric form
    finding, with no constitutive law or conservation of arc length.
    """
    if edges is None:
        edges = h['clips']
    ends = mold(h)[:, [0, -1]]
    nodes = {}
    marks = [{} for _ in range(N)]
    for i, j, z, q, _ in edges:
        k = nodes.setdefault((z, q), len(nodes))
        for a in (i, j):
            marks[a][z] = k

    n = len(nodes)
    A, B = np.zeros((n, n)), np.zeros((n, 2))
    segments = []
    for i, m in enumerate(marks):
        points = [(0, None)]+sorted(m.items())+[(H, None)]
        segments.append(points)
        for (a, k), (b, l) in zip(points, points[1:]):
            w = 1/(b-a)
            if k is not None:
                A[k, k] += w
                if l is None:
                    B[k] += w*ends[i, 1]
                else:
                    A[k, l] -= w
            if l is not None:
                A[l, l] += w
                if k is None:
                    B[l] += w*ends[i, 0]
                else:
                    A[l, k] -= w
    sol = np.linalg.solve(A, B) if n else np.empty((0, 2))
    if n and not np.allclose(np.einsum('ij,jk->ik', A, sol), B, rtol=0, atol=1e-9):
        raise ArithmeticError('Release equilibrium residual exceeded tolerance')
    ticks = np.arange(2*H+1)*.5
    out = np.empty((N, len(ticks), 2))
    for i, points in enumerate(segments):
        shaft = [a for a, _ in points]
        for d in (0, 1):
            vals = [ends[i, 0, d]]+[sol[k, d] for _, k in points[1:-1]]+[ends[i, 1, d]]
            out[i, :, d] = np.interp(ticks, shaft, vals)
    return out


@lru_cache(maxsize=32)
def sampling(n, intervals):
    if type(n) is not int or n <= 0:
        raise ValueError('Samples per step must be a positive integer')
    u = (np.arange(H*n)+.5)*intervals/(H*n)
    ix = u.astype(int)
    return ix, u-ix


def coverage(P, n=SAMPLES, width=WIDTH):
    """4x4 area fractions. Equal-width strips have sorted left AND right edges."""
    if not 0 < width <= 2:
        raise ValueError('Invalid projected width')
    ix, f = sampling(n, P.shape[1]-1)
    y = P[:, :, 0]
    a = np.sort((1-f)*y[:, ix]+f*y[:, ix+1], axis=0)
    left = np.maximum(a-width/2, -1.)
    right = np.minimum(a+width/2, 1.)
    left[1:] = np.maximum(left[1:], right[:-1])
    borders = np.arange(-.5, 1.01, .5)
    lens = np.maximum(0, np.minimum(right[:, :, None], borders)-left[:, :, None]).sum(0)
    return 2*np.diff(lens.reshape(4, -1, 4).mean(1), axis=1, prepend=0)


def error_pp(P, layout, n=SAMPLES):
    return 100*float(np.abs(coverage(P, n)-TARGETS[layout]).mean())


def connected(edges):
    """All fibers joined to one another, ignoring the shared end rings."""
    groups = [{i} for i in range(N)]
    for i, j, *_ in edges:
        merged = groups[i] | groups[j]
        for k in merged:
            groups[k] = merged
    return len(groups[0]) == N
