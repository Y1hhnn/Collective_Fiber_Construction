"""Check the existing meridians chart with 12 ring-to-ring passes.
Run from the repository root with python3 -m surface_study.ring_only_check /tmp/rings.csv
The old configuration is a reference, not a matched-path anchor intervention.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import B, H, K, RS, on_mold, settle, walk
from .joining_rate import select
from .sphere_anchors import assess, flattened, layout, release


def run(seed, mode='M', passes=12, reference=False, stride=1):
    if stride not in (1, 2) or passes % stride or (reference and stride != 1):
        raise ValueError('Both ends of each fiber must be fixed.')
    geometry = 'sphere' if reference else 'meridians'
    h = walk(seed, 'closed' if reference else geometry, mode, passes=passes)
    m = on_mold(h, geometry) / RS
    ids = select(h, .30)
    np.testing.assert_allclose(m[B:, 0], m[:-B, -1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(m, axis=2), 1, atol=1e-10, rtol=0)
    if reference:
        fixed = layout(m)['shift12']
        x = release(h, m, ids, fixed)
        lateral = np.stack([s[:-1, int(i % B >= 2)] for i, s in enumerate(h.uv)])
    else:
        fixed = np.arange(B * (passes*K + 1)).reshape(B, -1)[:, ::K*stride].ravel()
        x = (settle(m[:, [0, -1]], h.contacts, ids, audit=True) if stride == 1
             else release(h, m, ids, fixed))
        lateral = h.uv[:, :-1, 0]
        # A pass starts at k*pi/2 and ends at (k+1)*pi/2. Its endpoints
        # must lie on different meridian planes, including robot start/end.
        assert np.all(np.abs(np.diff(h.uv[:, :, 0], axis=1)) == 1)
        assert np.all((h.uv[:, :, 0] > 0) & (h.uv[:, :, 0] < H))
        assert np.all(h.uv[:, :, 1] == np.arange(H+1))
        axes = np.argmin(abs(m[:, [0, -1], :2]), axis=2)
        assert (axes[:, 0] != axes[:, 1]).all()
        assert all(c.i//B != c.j//B for c in h.contacts)
    assert len(fixed) == B * (passes//stride + 1)
    np.testing.assert_allclose(x[B:, 0], x[:-B, -1], atol=1e-10, rtol=0)
    pins = flattened(m).reshape(-1, 3)[fixed]
    np.testing.assert_allclose(flattened(x).reshape(-1, 3)[fixed], pins, atol=1e-10, rtol=0)
    off_ring = int((np.min(np.abs(pins[:, :2]), axis=1) > 1e-10).sum())
    if not reference:
        assert off_ring == 0
    for pts, events in ((m, h.contacts), (x, [h.contacts[k] for k in ids])):
        if events:
            err = np.array([pts[c.i,c.a]-pts[c.j,c.b] for c in events])
            assert np.max(abs(err)) < 1e-10
    return dict(seed=seed, geometry='old_midpoint' if reference else 'rings_only',
                mode=mode, stride=stride, off_ring=off_ring, crossings=len(h.contacts), clips=len(ids),
                choices=100*np.mean((lateral > 1) & (lateral < H-1)),
                length=float(RS*np.linalg.norm(np.diff(m,axis=1),axis=2).sum()),
                **assess(m, x, fixed))


def paired(seed):
    every, alternate = run(seed), run(seed, stride=2)
    for key in ('crossings','clips','length','choices'):
        assert every[key] == alternate[key]
    return [run(seed, reference=True), every, alternate, run(seed, 'MaskOld')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--n', type=int, default=500)
    parser.add_argument('--first', type=int, default=162100)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = pool.map(paired, range(args.first, args.first+args.n), chunksize=8)
        df = pd.DataFrame([r for trio in rows for r in trio])
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.dest, index=False, float_format='%.7f')
    groups = df.groupby(['geometry','mode','stride'])
    means = groups[['fixes','unique','off_ring','choices','crossings','clips','length',
                    'tv','core','shell','hull']].mean()
    means.insert(0, 'seeds', groups.size())
    means.to_csv(args.dest.with_name(args.dest.stem+'_means.csv'), float_format='%.5f')
    print(means.round(3).to_string())
