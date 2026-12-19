"""Shared constants and seeded inputs for cylinder trials."""
import random

B, W, H, PASSES = 4, 36, 24, 12
K = 2 * H  # Half-steps per pass, including intermediate crossings.
SENSE, REACH = 4, 6
P_TURN, INERTIA = .12, .10
PLATFORMS = ('fixed', 'mobile')

# The random stream draws 12 spans per block, regardless of the four-robot team.
# Three four-robot passes share each block.
TAPE_SIZE = 12

# Numeric streams are paired across conditions. Step 0 checks the active
# addresses, including every extra tape block generated on long runs.
STREAMS = {
    'tape_block': 400_000, 'heading': 91_301, 'joining': 2_300_000,
    'PR_sample': 32_000_000, 'PJ_sample': 33_000_000,
    'RandomK': 34_000_000, 'TK': 47_000_000,
    'intervention': 'RI/{seed}/{i}/{lap}/{step}',
}


def distance(a, b):
    return abs((a-b+W/2) % W - W/2)


def tape(seed):
    # Draw by (robot, layer), independent of the asynchronous completion order.
    rng = random.Random(seed)
    phase = rng.randrange(W)
    home = [(phase+3*i) % W for i in range(TAPE_SIZE)]
    start = [rng.uniform(0, 3) for _ in home]
    turns = [1, -1]*(TAPE_SIZE//2)
    random.Random(seed+STREAMS['heading']).shuffle(turns)
    noise = [[(rng.uniform(.65, 1.35), rng.random()) for _ in range(H)] for i in home]
    return home, start, turns, noise
