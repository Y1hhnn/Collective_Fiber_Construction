"""Shared crossing uniforms and matched clip counts."""
import random

import numpy as np

from .task import STREAMS

PERCENT = tuple(range(0, 101, 10))
DRAWS = 4


def coins(h):
    rng = np.random.Generator(np.random.PCG64(h.seed+STREAMS['joining']))
    return rng.random(len(h.contacts))


def paired_random(h,k,draws):
    rng = random.Random(STREAMS['RandomK']+h.seed)
    return [sorted(rng.sample(range(len(h.contacts)),k)) for _ in range(draws)]

def target_matched(h,target,k):
    """Offline only. Rank by centered contraction, break ties by seeded uniforms."""
    from .policy import fields
    if not 0 <= k <= len(h.contacts):
        raise ValueError('Invalid matched clip count')
    demand,_ = fields(target)
    rng = random.Random(STREAMS['TK']+h.seed)
    order = sorted(range(len(h.contacts)),
                   key=lambda i:(-demand[h.contacts[i].u][h.contacts[i].v],rng.random()))
    return sorted(order[:k])
