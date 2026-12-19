"""Quadrature convergence on paired physical releases and analytic discrimination controls."""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np

from .metrics import DEFAULT, Resolution, projected, distance, reference, target_distance
from .target_design import CHECK, BASE, PLATFORMS, build, csv, load_lock


def benchmark(folder):
    folder = Path(folder)
    lock, designs = load_lock(folder)
    trials = []
    for seed in CHECK[:4]:
        for platform in PLATFORMS:
            cache = {}
            for key, probe in lock['probes'][platform].items():
                material = build(seed, platform, BASE[probe], cache)[0]
                trials.append((key, material))
    grids = {
        'coarse': Resolution(12,8,48,8), 'default': DEFAULT,
        **{key: replace(DEFAULT, **{key:2*v}) for key,v in asdict(DEFAULT).items()},
        'fine': Resolution(48,32,96,32)}
    raw, rows = {}, []
    for label, grid in grids.items():
        reference.cache_clear()
        refs = {k:reference(t,grid) for k,t in designs.items()}
        dt, scores = [], []
        for k,m in trials:
            start = perf_counter()
            proj = projected(m.sections(grid.h), grid)
            val = distance(proj, refs[k])
            dt.append((perf_counter()-start)*1e3)
            one, two = ('T2','T3') if designs[k].m == designs['T1'].m else ('T5','T6')
            scores.append((val,distance(proj,refs[one])-distance(proj,refs[two])))
        raw[label] = np.asarray(scores)
        rows.append(dict(grid=label, **asdict(grid), n=len(trials), median_ms=np.median(dt),
                         mean_sw=raw[label][:,0].mean(), helix_distance=distance(refs['T2'],refs['T3'])))
        del refs
    for row in rows:
        delta = np.abs(raw[row['grid']]-raw['fine'])
        row.update(mae=delta[:,0].mean(), max_error=delta[:,0].max(),
                   mean_helix_contrast_error=delta[:,1].mean())
    csv(folder,'convergence',rows)
    reference.cache_clear()
    contrasts = []
    for i, (x, a) in enumerate(designs.items()):
        for y, b in list(designs.items())[i:]:
            contrasts.append(dict(left=x, right=y, sw=target_distance(a,b)))
    csv(folder, 'distances', contrasts)
