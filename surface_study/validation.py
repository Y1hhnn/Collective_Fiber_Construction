"""Validation of a standalone Step 0 result bundle or its compact publication."""
import json
from dataclasses import asdict
from pathlib import Path
from itertools import combinations_with_replacement, product
import numpy as np
import pandas as pd
from .targets import targets, TURNS, CONFIG
from .task import PLATFORMS, B, H, W, PASSES
from .metrics import DEFAULT
from .probes import STATS
from .target_design import (CHECK, SURVEY, ROUTING, MAIN_DESIGN, M_GRID, S_GRID, A_GRID, TOL, MIN_GAP, BASE,
                            audit_seeds, choose, digest, write, load_lock)

DATA = Path(__file__).parent/'data'
TABLES = ('targets.json','selection.json','survey.json','probes.csv','candidates.csv',
          'verification.csv','profiles.csv','swaps.csv','amplitudes.csv','convergence.csv','distances.csv')
RAW = ('survey.npz','raw_verification.csv','raw_swaps.csv','raw_profiles.csv','raw_amplitudes.csv')


def validate(folder, source):
    designs = targets(source)
    cfg = json.loads(Path(source).read_text())
    lock = json.loads((folder/'selection.json').read_text())
    meta = json.loads((folder/'survey.json').read_text())
    if (meta.get('routing') != ROUTING or meta['offsets'] != audit_seeds() or meta['probes'] != [asdict(p) for p in BASE]
            or meta['stats'] != list(STATS) or meta['platforms'] != list(PLATFORMS)
            or meta['seeds'] != [SURVEY[0], SURVEY[-1]] or lock['survey'] != meta['seeds']
            or lock['check'] != [CHECK[0], CHECK[-1]]):
        raise ValueError('Probe or random stream definition changed')
    if (lock.get('design') != list(MAIN_DESIGN) or lock['grid'] != dict(m=list(M_GRID), sigma=list(S_GRID), amplitude=list(A_GRID))
            or lock['tolerance'] != TOL.tolist() or lock['min_gap'] != MIN_GAP):
        raise ValueError('Selection criteria changed')
    if any(cfg[k] != v for k,v in dict(robots=B, passes=PASSES, steps=H, slots=W, platforms=list(PLATFORMS)).items()):
        raise ValueError('Incorrect task definition')
    chosen = lock['selected']
    expected = list(product([chosen['small'], chosen['large']], TURNS))
    if list(designs) != ['T'+str(i+1) for i in range(len(expected))]:
        raise ValueError('Incorrect task IDs')
    for (m, name), q in zip(expected, designs.values()):
        if (m, name, chosen['sigma'], chosen['amplitude'] if TURNS[name] else 0., 0.) != (
                q.m, q.pattern, q.sigma, q.amplitude, q.phase):
            raise ValueError('Inconsistent target parameters')
    if digest(source) != lock['files']['targets.json']:
        raise ValueError('Target definitions differ from selected tasks')
    for path in ('survey.json','probes.csv','candidates.csv'):
        if digest(folder/path) != lock['files'][path]:
            raise ValueError('Screening table changed')
    probes = pd.read_csv(folder/'probes.csv')
    if list(zip(probes.platform, probes.probe)) != list(product(PLATFORMS,range(len(BASE)))):
        raise ValueError('Incomplete screening summary')
    # The compact tables must reproduce the discrete decisions even after CSV rounding.
    values = probes[list(STATS)].to_numpy().reshape(1, len(PLATFORMS), len(BASE), -1)
    params, picks, rows, _ = choose(values)
    if (picks != lock['probes'] or params != cfg['targets']
            or len(rows) != len(pd.read_csv(folder/'candidates.csv'))):
        raise ValueError('Selection differs from the compact screening results')
    keys = set(product(PLATFORMS, designs))
    helix = {k for k,v in designs.items() if TURNS[v.pattern]}
    pairs = {(b, x, y) for b in PLATFORMS for x,a in designs.items() for y,c in designs.items()
             if x < y and (a.m == c.m or a.pattern == c.pattern)}
    def table(name, columns, expected_keys):
        frame = pd.read_csv(folder/(name+'.csv'))
        if (len(frame) != len(expected_keys) or set(map(tuple, frame[columns].values)) != expected_keys
                or not (frame.n == len(CHECK)).all() or not np.isfinite(frame.select_dtypes('number')).all().all()):
            raise ValueError('Incomplete or invalid '+name)
        return frame
    frame = table('verification', ['platform','target'], keys)
    table('swaps', ['platform','left','right'], pairs)
    table('amplitudes', ['platform','target','amplitude'], set(product(PLATFORMS, helix, (0., *A_GRID))))
    profiles = pd.read_csv(folder/'profiles.csv')
    if (len(profiles) != len(keys)*H or profiles.duplicated(['platform','target','h']).any()
            or set(zip(profiles.platform, profiles.target)) != keys or not (profiles.n == len(CHECK)).all()
            or not np.isfinite(profiles.select_dtypes('number')).all().all()
            or not np.allclose(np.sort(profiles.h),np.repeat(DEFAULT.h,len(keys)),rtol=0,atol=1e-9)):
        raise ValueError('Incomplete height profiles')
    d = pd.read_csv(folder/'distances.csv')
    if (list(zip(d.left,d.right)) != list(combinations_with_replacement(designs,2))
            or not (d.loc[d.left==d.right,'sw']==0).all() or not (d.loc[d.left!=d.right,'sw']>0).all()):
        raise ValueError('Target discrimination failed')
    bench = pd.read_csv(folder/'convergence.csv').set_index('grid')
    if (set(bench.index) != {'coarse', 'default', 'fine', *asdict(DEFAULT)}
            or not np.isfinite(bench.to_numpy()).all()
            or any(bench.loc['default',k] != v for k,v in asdict(DEFAULT).items())):
        raise ValueError('Incomplete metric benchmark')
    return dict(targets=len(designs), survey_seeds=len(SURVEY), check_seeds=len(CHECK),
                survey_builds=len(PLATFORMS)*len(SURVEY)*len(BASE), check_cells=len(frame),
                check_builds=len(CHECK)*len(PLATFORMS)*(len(designs)-len(helix)+2*len(helix)*(1+len(A_GRID))),
                metric=asdict(DEFAULT))


def finish(folder):
    folder = Path(folder)
    load_lock(folder)
    record = validate(folder, folder/'targets.json')
    record['files'] = {f:digest(folder/f) for f in TABLES}
    record['raw'] = {f:digest(folder/f) for f in RAW}
    write(folder/'complete.json', record)
    return record


def check(path=None):
    folder = Path(path) if path else DATA
    source = folder/'targets.json' if path else CONFIG
    manifest = json.loads((folder/'complete.json').read_text())
    if set(manifest['files']) != set(TABLES) or set(manifest['raw']) != set(RAW):
        raise ValueError('Invalid file list')
    for f in TABLES:
        if digest(source if f=='targets.json' else folder/f) != manifest['files'][f]:
            raise ValueError(f+' changed')
    if path:
        if any(digest(folder/f)!=manifest['raw'][f] for f in RAW):
            raise ValueError('Invalid raw files')
        load_lock(folder)
    summary = validate(folder, source)
    if any(manifest[k]!=v for k,v in summary.items()):
        raise ValueError('Incorrect experiment totals')
    return summary


def check_archive(name):
    """Verify immutable downstream files from commit 8d35c1d, never use them for deployment."""
    expected = {
        'phase_b':'c3559e23f50af1109c1849cef24e6eaa868ed69c501ee47aef71e342c446106c',
        'phase_c':'8ad8bca08639be96725ccdc612e9470c0c98759d1ff660b467d8ea3c17525e23'}
    directory = DATA/name
    path = directory/'complete.json'
    if digest(path)!=expected[name]:
        raise ValueError('Archived manifest changed')
    manifest = json.loads(path.read_text())
    for f,sha in manifest['published'].items():
        if digest(directory/f)!=sha:
            raise ValueError('Changed archived file: '+f)
    return manifest['summary']
