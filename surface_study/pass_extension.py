"""Follow-up to the four-agent material-history screen. Run from the repository root.
Uses existing point policies, fixed targets and material accounting. No PR/PJ or hardware.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import t

from .joining_rate import select
from .joining_validation import TARGETS, discrimination, evaluate, on_mold, walk

PASSES = (4, 6, 8, 12, 16, 20)
MODES = ('M', 'MaskOld')
DRAWS = 4
START = 175000


def paired(seed):
    rows = []
    for p in PASSES:
        common = None
        for mode in MODES:
            h = walk(seed, 'periodic', mode, passes=p)
            mold = on_mold(h, 'cylinder')
            assert mold.shape == (4*p, 49, 3)
            np.testing.assert_allclose(mold[4:, 0], mold[:-4, -1], atol=1e-10)
            length = np.linalg.norm(np.diff(mold, axis=1), axis=2).sum()
            if common is not None:
                np.testing.assert_allclose(length, common, rtol=1e-12)
            common = length
            base = dict(seed=seed, passes=p, mode=mode, crossings=len(h.contacts),
                        length=length)
            # Shared construction with different clip sets. Random30 ignores all targets.
            blind, mass = evaluate(h, mold, select(h, .30))
            empty, _ = evaluate(h, mold, [])
            for policy, values in [('Random30', blind), ('NoJoin', empty)]:
                rows.append(dict(base, policy=policy, clips=values[0], inner=values[2],
                                 tv=values[3:].mean(), swap=0., accuracy=100/3,
                                 **dict(zip(TARGETS, values[3:]))))
            # Angle-uniform target has zero modulation, so reuse its identical Random30 replay.
            items = [(blind, mass)] + [evaluate(h, mold, select(h, .30, j)) for j in (1, 2)]
            scores = np.array([x[0] for x in items])
            tv, _, swap, accuracy, *diagonal = discrimination([x[1] for x in items], scores[:, 3:])
            rows.append(dict(base, policy='Target', clips=scores[:, 0].mean(),
                             inner=scores[:, 2].mean(), tv=tv, swap=swap, accuracy=accuracy,
                             **dict(zip(TARGETS, diagonal))))
            # Offline only. About 107 clips at 12 passes in the old screen, rounded to 9/pass
            # for the full team. Same clip events per deposited length across all long runs.
            if p >= 12:
                k = 9*p
                if k > len(h.contacts):
                    raise ValueError('Insufficient crossings for fixed-rate comparison')
                rng = random.Random(13_000_000 + seed)
                mean = np.mean([evaluate(h, mold, sorted(rng.sample(range(len(h.contacts)), k)))[0]
                                for _ in range(DRAWS)], axis=0)
                rows.append(dict(base, policy='Matched', clips=mean[0], inner=mean[2],
                                 tv=mean[3:].mean(), swap=0., accuracy=100/3,
                                 **dict(zip(TARGETS, mean[3:]))))
    return rows


def summarize(df, dest):
    if df.duplicated(['seed','passes','mode','policy']).any() or df.isna().any().any():
        raise ValueError('Invalid seed or missing value')
    n = df.seed.nunique()
    if len(df) != 42*n or n < 2:
        raise ValueError('Incomplete study')
    averages = df.groupby(['policy', 'passes', 'mode']).mean(numeric_only=True).drop(columns='seed')
    averages.to_csv(dest/'means.csv',float_format='%.8f')
    rows = []
    effects_by_policy = {}

    def record(contrast, v, policy):
        if len(v) != n or not np.isfinite(v).all():
            raise ValueError('Unpaired contrast')
        m = v.mean()
        e = t.ppf(.975, n-1)*v.sem()
        rows.append(dict(policy=policy,contrast=contrast,n=n,diff=m,lo=m-e,hi=m+e))

    for policy, sub in df.groupby('policy'):
        wide = sub.pivot(index='seed', columns=['mode','passes'])
        effects = wide.tv.M - wide.tv.MaskOld
        effects_by_policy[policy] = effects
        for p in effects:
            record(f'M - MaskOld {p}', effects[p], policy)
        if 4 in effects:
            record('change 12 - 4', effects[12]-effects[4], policy)
        for p, q in [(16,12), (20,12), (20,16)]:
            record(f'change {p} - {q}', effects[p]-effects[q], policy)
            for mode in MODES:
                for key in (['tv', 'swap', 'accuracy'] if policy=='Target' else ['tv']):
                    record(f'{mode} {key} {p} - {q}', wide[key][mode][p]-wide[key][mode][q], policy)
    interaction = effects_by_policy['Random30'] - effects_by_policy['NoJoin']
    for p in PASSES:
        record(f'observation x joining {p}', interaction[p], 'Random30 - NoJoin')
    record('interaction 12 - 4', interaction[12]-interaction[4], 'Random30 - NoJoin')
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(dest/'contrasts.csv',index=False,float_format='%.8f')
    print(averages[['tv','clips','inner','swap','accuracy']].round(3).to_string())
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest', type=Path)
    ap.add_argument('--first', type=int, default=START)
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = ex.map(paired, range(args.first,args.first+args.n), chunksize=3)
        df = pd.DataFrame([row for block in results for row in block])
    df.to_csv(args.dest/'replays.csv',index=False,float_format='%.10f')
    summarize(df,args.dest)
