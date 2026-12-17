"""Study I execution. No robot volume, collision model, clip time or global solve."""
import heapq
import random
from collections import Counter
from . import policy
from .contact import snapshot
from .task import (N, W, H, SENSE, REACH, MOVE_COST, P_TURN, TARGETS,
                   Study, cell, distance)


def tape(seed):
    # Draw by (robot, layer), independent of the asynchronous completion order.
    rng = random.Random(seed)
    phase = rng.randrange(W)
    home = [(phase+3*i) % W for i in range(N)]
    start = [rng.uniform(0, 3) for _ in home]
    turns = [1, -1]*(N//2)
    random.Random(seed+91301).shuffle(turns)
    noise = [[(rng.uniform(.65, 1.35), rng.random()) for _ in range(H)] for i in home]
    return home, start, turns, noise


def observe(mode, x, deposited):
    if mode == 'Base':
        return ()
    return tuple(sorted({(a, s) for a, s, q, _ in deposited
                         if distance(x, q+.5) <= SENSE}))


def crossings(completed, deposited):
    """Only opposite diagonals of a common cell within the same axial step."""
    _, s, q = completed
    for _, v, w, j in deposited:
        if q == w and s == -v:
            yield j


def build(seed: int, study: Study, *, audit=None, target=None, joiner=None):
    """Optional audit is an append-only record, never consulted by a policy."""
    if (study.rule == 'custom') != (joiner is not None):
        raise ValueError('Use a joiner exactly for the custom rule')
    target = TARGETS[study.layout] if target is None else tuple(tuple(row) for row in target)
    if (len(target) != 4 or any(len(row) != 4 or any(not 0 <= v <= 1 for v in row)
                                for row in target)):
        raise ValueError('Expected four by four fractional target')
    joined = [set() for _ in range(H)]
    home, start, turns, noise = tape(seed)
    heading, base = turns.copy(), home.copy()
    paths = [[x] for x in home]
    placed = [[] for _ in range(H)]
    active, busy = {}, Counter()
    anchors = [[0, H] for _ in home]
    peers = [set() for _ in home]
    steps, contacts, clips = [], [], []
    moves = reused = 0
    mobile = study.platform == 'mobile'
    queue = [(t, i, 0) for i, t in enumerate(start)]
    heapq.heapify(queue)
    while queue:
        t, i, z = heapq.heappop(queue)
        if z:
            edge = active.pop(i)
            a, s, q = edge
            for j in crossings(edge, placed[z-1]):
                u = z-.5
                event = (i, j, u, q, t)
                contacts.append(event)
                if joiner is not None:
                    view = snapshot(study.mode, u, q, home[i], s, anchors[i],
                                    placed[z-1], j, joined[z-1], target)
                    join = bool(joiner(view))
                elif study.rule == 'hybrid':
                    oi = min(abs(u-v) for v in anchors[i])
                    oj = min(abs(u-v) for v in anchors[j])
                    join = policy.hybrid(policy.PartnerContact(j not in peers[i], oi, oj))
                elif study.rule in ('local', 'map'):
                    contact = (policy.Location(u, q) if study.rule == 'map' else
                               policy.LocalContact(u, q, home[i], s))
                    join = policy.predict(study.platform, contact) > 0.
                else:
                    join = study.rule == 'all'
                if join:
                    clips.append(event)
                    joined[z-1].add(q)
                    for k, partner in ((i, j), (j, i)):
                        anchors[k].append(u)
                        peers[k].add(partner)
            placed[z-1].append((a, s, q, i))
        if z == H:
            continue

        x = paths[i][-1]
        if not mobile and distance(x, base[i]) == REACH:
            heading[i] = 1 if (x+REACH) % W == base[i] else -1
        dt, r = noise[i][z]
        forced = r < P_TURN
        pref = -heading[i] if forced else heading[i]
        options = tuple(policy.Option(s, busy[z, x, s]) for s in (pref, -pref)
                        if mobile or distance(x+s, base[i]) <= REACH)
        obs = policy.Observation(x, pref, forced, target[z//(H//4)],
                                 observe(study.mode, x, placed[z]), options)
        s = policy.choose(obs)
        if audit is not None:
            audit.append((i, z, t, obs))
        end = (x+s) % W
        move = distance(end, base[i]) > REACH
        if move:
            base[i] = (base[i]+s) % W
            moves += 1
        reused += int(busy[z, x, s] > 0)
        busy[z, x, s] += 1
        active[i] = (x, s, cell(x, s))
        eta = t+dt+MOVE_COST*move
        steps.append((i, z, x, s, base[i], t, eta))
        paths[i].append(end)
        heapq.heappush(queue, (eta, i, z+1))
    if len(steps) != N*H or active:
        raise RuntimeError('Incomplete Study I execution')
    return dict(seed=seed, platform=study.platform, mode=study.mode, rule=study.rule,
                layout=study.layout, target=target, paths=paths, home=home, steps=steps, contacts=contacts,
                clips=clips, moves=moves, reused=reused, time=t)
