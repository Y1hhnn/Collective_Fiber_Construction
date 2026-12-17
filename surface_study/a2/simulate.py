"""Study I on the A2 development seeds. No target is read during construction."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

from ..a1.model import (B, H, PASSES, PLATFORMS, RATE, W, check_path, clip_ids,
                        on_mold, evaluate, performance)
from ..a1.validate import protocol
from ..geometry import walk

MODES = ('MaskOld', 'M')
K = {12: 108, 16: 144, 20: 180}
DRAWS = 4
STAGES = ('early', 'middle', 'late')


def plan():
    cfg = protocol()
    start, end = cfg['seed_ranges_inclusive']['a2_development']
    return dict(study='A2-cylinder-v1', parent=cfg['id'], target_sha256=cfg['target_sha256'],
                first=start, last=end, passes=list(PASSES), platforms=list(PLATFORMS),
                random_rate=RATE, matched_k={str(k): v for k,v in K.items()}, draws=DRAWS,
                stage_passes=[[1,4],[5,8],[9,12]], stage_draws_per_baseline=1,
                unit='paired construction seed',
                eligible='two reachable directions, equal reserved load, no forced turn',
                sampling='one uniform disagreement per stage and baseline, weighted by disagreements / eligible')


def matched(h, k, draws=DRAWS):
    """Offline uniform draws without replacement within each set. Empty if infeasible."""
    if len(h.contacts) < k:
        return []
    rng = random.Random(13_000_000 + h.seed)
    return [sorted(rng.sample(range(len(h.contacts)), k)) for _ in range(draws)]


def path_id(h):
    return sha256(h.uv.astype('<i2').tobytes() + h.times.astype('<f8').tobytes()).hexdigest()


def score(h, mold, ids):
    _, mass = evaluate(h, mold, ids)
    # One target-blind construction scored against all three density fields.
    result = performance([mass]*3)
    if abs(result['swap']) > 1e-10:
        raise ArithmeticError('Target-blind swap failed')
    return result


def alternate(h, platform, log, index):
    """Rebuild the same asynchronous history. Only the focal observation changes."""
    agent, p, step, free, old, before, after = log[index]
    if not (free and old and before != after):
        raise ValueError('Expected an eligible disagreement')
    other = walk(h.seed, 'periodic', h.mode, passes=12, platform=platform,
                 flip_at=(agent,p,step))
    check_path(other, platform, 12)
    if not np.array_equal(h.times, other.times):
        raise ArithmeticError('Changed the exogenous clock')
    # Include actions still in flight at the intervention. The log has decision order.
    i,j,r = np.array([item[:3] for item in log[:index+1]]).T
    spans = j*B+i
    u = h.uv[spans,r+1,0]
    v = other.uv[spans,r+1,0]
    x = h.uv[agent+B*p,step,0]
    if not np.array_equal(u[:-1],v[:-1]) or u[-1] != (x+before)%W or v[-1] != (x+after)%W:
        raise ArithmeticError('Unmatched prefix or failed intervention')
    return other


def intervention(h, platform, log, base):
    """Stratify on the shadow action. Agreement implies an exactly zero effect."""
    if len(log) != 12*B*H or any(old or a!=b for _,p,_,_,old,a,b in log if p==0):
        raise ArithmeticError('Incomplete observations or first-pass leakage')
    if any(a!=b and not (free and old) for _,_,_,free,old,a,b in log):
        raise ArithmeticError('Invalid shadow choice')
    for stage,label in enumerate(STAGES):
        cohort = [i for i,x in enumerate(log) if x[1]//4==stage]
        free = [i for i in cohort if log[i][3]]
        changed = [i for i in free if log[i][-2]!=log[i][-1]]
        row = dict(seed=h.seed,platform=platform,mode=h.mode,stage=label,
                   decisions=len(cohort),seen=sum(log[i][4]>0 for i in cohort),
                   eligible=len(free),disagree=len(changed),agent=-1,pass_id=-1,step=-1,
                   before=0,after=0,base=base,switched=base)
        if changed:
            rng = random.Random(17_000_000 + 10*h.seed + stage)
            index = rng.choice(changed)
            alt = alternate(h,platform,log,index)
            i,p,r,_,_,a,b = log[index]
            field = score(alt,on_mold(alt,'cylinder'),clip_ids(alt,'random'))
            row.update(agent=i,pass_id=p,step=r,before=a,after=b,switched=field['tv'])
        yield row


def simulate(seed):
    rows, steps = [], []
    for platform in PLATFORMS:
        for p in PASSES:
            paired_times = None
            for mode in MODES:
                log = [] if p==12 else None
                h = walk(seed,'periodic',mode,passes=p,platform=platform,observation_log=log)
                check_path(h,platform,p)
                if paired_times is not None and not np.array_equal(paired_times,h.times):
                    raise ArithmeticError('Inconsistent step durations')
                paired_times = h.times
                mold = on_mold(h,'cylinder')
                info = dict(seed=seed,platform=platform,passes=p,mode=mode,
                            path=path_id(h),crossings=len(h.contacts))
                def replay(rule, ids, draw=0):
                    row = dict(info,rule=rule,draw=draw,clips=len(ids),**score(h,mold,ids))
                    rows.append(row)
                    return row['tv']
                baseline = replay('random',clip_ids(h,'random'))
                if p==12:
                    replay('none',[])
                    steps.extend(intervention(h,platform,log,baseline))
                if p in K:
                    samples = matched(h,K[p])
                    for draw,ids in enumerate(samples,1):
                        replay('matched',ids,draw)
                    # No substitution. Missing pairs are audited from the crossing counts.
                if path_id(h) != info['path']:
                    raise ArithmeticError('Replay altered its source path')
    return rows,steps


def run(dest,workers):
    cfg = plan()
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    rows,steps = [],[]
    seeds = range(cfg['first'],cfg['last']+1)
    with ProcessPoolExecutor(workers) as pool:
        for n,(batch,events) in enumerate(pool.map(simulate,seeds,chunksize=2),1):
            rows.extend(batch)
            steps.extend(events)
            if n%50==0:
                print(f'{n}/{len(seeds)} seeds',flush=True)
    pd.DataFrame(rows).to_csv(dest/'scores.csv',index=False,float_format='%.13g')
    pd.DataFrame(steps).to_csv(dest/'interventions.csv',index=False,float_format='%.13g')
    (dest/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
