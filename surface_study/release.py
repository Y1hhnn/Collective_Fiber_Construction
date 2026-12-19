"""Contact records and force-density equilibrium with fixed span endpoints."""
from dataclasses import dataclass

import numpy as np

from .task import K


@dataclass(frozen=True)
class Contact:
    i: int
    j: int
    u: int  # lower-left cell corner
    v: int
    a: int  # half-step index on i
    b: int  # half-step index on j
    time: float
    slope: int
    count: int  # earlier completed traces at the crossing


@dataclass
class Run:
    seed: int
    mode: str
    uv: np.ndarray
    times: np.ndarray
    contacts: list


def settle(ends, contacts, selected, audit=False):
    """Eliminate free degree-two nodes. Only endpoints are fixed after release.

    A closed clip binds its two material points. Distinct pairs at a repeated
    crossing remain separate unless they actually share a material point.
    """
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for index in selected:
        c = contacts[index]
        parent[find((c.i, c.a))] = find((c.j, c.b))
    keys = {}
    marks = [dict() for _ in range(len(ends))]
    for i, a in parent:
        marks[i][a] = keys.setdefault(find((i, a)), len(keys))
    m = len(keys)
    if not m:
        return ends[:, :1] + (ends[:, 1:]-ends[:, :1])*np.linspace(0, 1, K+1)[None, :, None]
    A, rhs = np.zeros((m, m)), np.zeros((m, 3))
    links = []
    for i, nodes in enumerate(marks):
        ids = [(0, None), *sorted(nodes.items()), (K, None)]
        links.append(ids)
        for (u, a), (v, b) in zip(ids, ids[1:]):
            w = 1./(v-u)
            if a is not None:
                A[a, a] += w
                if b is None:
                    rhs[a] += w*ends[i, 1]
                else:
                    A[a, b] -= w
            if b is not None:
                A[b, b] += w
                if a is None:
                    rhs[b] += w*ends[i, 0]
                else:
                    A[b, a] -= w
    xyz = np.linalg.solve(A, rhs)
    if audit and not np.allclose(np.einsum('ij,jk->ik', A, xyz), rhs, rtol=0, atol=1e-10):
        raise ArithmeticError('XYZ residual')
    result = np.empty((len(ends), K+1, 3))
    ticks = np.arange(K+1)
    for i, ids in enumerate(links):
        coords = np.stack([ends[i, 0], *(xyz[j] for _, j in ids[1:-1]), ends[i, 1]])
        t = [u for u, _ in ids]
        for j in range(3):
            result[i, :, j] = np.interp(ticks, t, coords[:, j])
    return result
