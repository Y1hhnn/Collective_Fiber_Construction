"""Point agents on a bounded (u,v) chart and an XYZ force-density solve."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappush, heappop
import numpy as np

from fiber.construction import tape
from fiber.policy import hybrid, PartnerContact
from fiber.task import SENSE, P_TURN, INERTIA, H

B, PASSES = 4, 4
N = B * PASSES
K = 2 * H
TWIST = .72
RISE = 1.18
FRAMES = {'saddle': TWIST, 'flat': 0.}
# Each (x,y) quadrant receives 25% of all material. Entries are fractions
# within a quadrant from the opposite side of the saddle to its high side.
TARGETS = {'diagonal': (.08, .48, .44), 'middle': (.04, .80, .16)}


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


def propose(x, directions, preferred, forced, load, seen):
    """Only adjacent reservations and completed anonymous traces in one strip."""
    def rank(s):
        mid = x + .5*s
        # Equal in-plane demand. Discount denser nearby cells, both slopes.
        pressure = sum((SENSE+1-abs(mid-q))/(SENSE+1) for q in seen)
        value = 0 if forced else round(-pressure + INERTIA*(s == preferred), 9)
        return -load[s], value, s == preferred
    return max(directions, key=rank)


def build(seed, mode='M'):
    """Arrival before decision at equal time. No joins enter the routing state."""
    if mode not in ('M', 'Base'):
        raise ValueError(mode)
    _, starts, heading, noise = tape(seed)
    noise += tape(seed+400000)[3]
    points = [[(6, 0)], [(17, H)], [(0, 17)], [(H, 6)]]
    # Each pair starts at opposite sides. Use both parities to allow X crossings.
    times = [[t] for t in starts[:B]]
    queue = []
    for i in range(B):
        heappush(queue, (starts[i], 1, i, 0, None))
    placed, loads, contacts = defaultdict(list), Counter(), []
    while queue:
        t, decision, i, k, info = heappop(queue)
        p, r = divmod(k, H)
        span = B*p+i
        if not decision:
            end, cell, slope = info
            points[i].append(end)
            times[i].append(t)
            for other, sign, half in placed[cell]:
                if sign != slope and other % B != i:
                    contacts.append(Contact(span, other, *cell, 2*r+1, half, t,
                                            slope, len(placed[cell])))
            placed[cell].append((span, slope, 2*r+1))
            if k+1 < H*PASSES:
                heappush(queue, (t + (1. if r == H-1 else 0.), 1, i, k+1, None))
            continue
        u, v = points[i][-1]
        axis = 1 if i < 2 else 0
        lateral = 1-axis
        x = (u, v)[lateral]
        forward = 1 if (p+i) % 2 == 0 else -1
        strip = (u, v)[axis] - (forward < 0)
        # The other two edges cannot be used to wrap or start a new pass.
        options = [s for s in (-1, 1) if 0 < x+s < H]
        adjacent = {}
        for s in options:
            q = min(x, x+s)
            cell = (q, strip) if axis else (strip, q)
            adjacent[s] = (cell, s*forward)
        seen = []
        if mode == 'M':
            for q in range(max(0, x-SENSE), min(H, x+SENSE)):
                cell = (q, strip) if axis else (strip, q)
                seen.extend(q+.5 for _ in placed.get(cell, ()))
        dt, coin = noise[span][r]
        forced = coin < P_TURN
        pref = -heading[i] if forced else heading[i]
        s = propose(x, options, pref, forced, {s: loads[adjacent[s]] for s in options}, seen)
        heading[i] = s
        end = (u+s, v+forward) if axis else (u+forward, v+s)
        loads[adjacent[s]] += 1
        heappush(queue, (t+dt, 0, i, k, (end, *adjacent[s])))
    uv = np.array([points[i][p*H:p*H+H+1] for p in range(PASSES) for i in range(B)])
    return Run(seed, mode, uv, np.asarray(times), contacts)


def hybrid_ids(run):
    pairs, marks, chosen = set(), [[0, K] for _ in range(len(run.uv))], []
    for n, c in enumerate(run.contacts):
        pair = tuple(sorted((c.i, c.j)))
        d1 = min(abs(c.a-a) for a in marks[c.i])/2
        d2 = min(abs(c.b-b) for b in marks[c.j])/2
        if hybrid(PartnerContact(pair not in pairs, d1, d2)):
            marks[c.i].append(c.a)
            marks[c.j].append(c.b)
            chosen.append(n)
            pairs.add(pair)
    return chosen


def surface(uv, twist, rise=RISE):
    """A removable cap on a ruled frame. The cap is exactly zero on all rails."""
    x, y = np.moveaxis(np.asarray(uv)/H*2-1, -1, 0)
    return np.stack((x, y, twist*x*y + rise*(1-x*x)*(1-y*y)), axis=-1)


def on_mold(run, twist, rise=RISE):
    uv = np.empty((N, K+1, 2))
    uv[:, ::2] = run.uv
    uv[:, 1::2] = (run.uv[:, :-1]+run.uv[:, 1:])/2
    return surface(uv, twist, rise)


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


def target(name):
    p = np.array(TARGETS[name])
    return np.stack([p, p[::-1], p[::-1], p]) / 4


def material(mold):
    length = np.linalg.norm(np.diff(mold, axis=1), axis=2)
    return length / length.sum()


def distribution(xyz, mass):
    """Integrate reference material exactly across the four dividing planes.

    Quadrant order --, -+, +-, ++. Layer order low, middle, high.
    Each half-step is a linear map of its own on-mold material coordinate.
    """
    a, b = xyz[:, :-1].reshape(-1, 3), xyz[:, 1:].reshape(-1, 3)
    d = b-a
    planes = ((0, 0.), (1, 0.), (2, -TWIST/3), (2, TWIST/3))
    cuts = [np.zeros(len(a)), np.ones(len(a))]
    for j, boundary in planes:
        t = np.zeros(len(a))
        np.divide(boundary-a[:, j], d[:, j], out=t, where=np.abs(d[:, j]) > 1e-12)
        cuts.append(t.clip(0, 1))
    ts = np.sort(np.stack(cuts, axis=1), axis=1)
    i, l = np.nonzero(np.diff(ts, axis=1) > 0)
    u, v = ts[i, l], ts[i, l+1]
    pos = a[i] + d[i]*((u+v)/2)[:, None]
    # Half-open cells. Collapse numerical jitter on a plane.
    x, y, z = pos.round(12).T
    region = (x >= 0)*6 + (y >= 0)*3 + (z >= -TWIST/3).astype(int) + (z >= TWIST/3)
    return np.bincount(region, weights=mass.ravel()[i]*(v-u), minlength=12).reshape(4, 3)


def error(actual, desired):
    """Total variation of two normalized material maps in percentage points."""
    return float(50*np.abs(actual-desired).sum())
