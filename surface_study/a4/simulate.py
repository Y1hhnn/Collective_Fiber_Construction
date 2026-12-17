"""Held-out paired constructions. Reuse the observation and prediction code frozen in A2/A3."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..a1.model import (B, PASSES, PLATFORMS, TARGETS, check_path, clip_ids,
                        evaluate, on_mold, performance, reactive, route)
from ..a1.validate import protocol
from ..a2.simulate import DRAWS, K, path_id, simulate
from ..a3.fit import frozen
from ..a3.rollout import paired_random, rejoin, reroute
from ..a3.trials import PASSES as MAIN, batch as labels, coupled_rj, run_path

HERE = Path(__file__).parent
MODELS = HERE.parent/'data/a3'
TABLES = ('study_i','interventions','study_ii','actions','decisions')
BRANCHES = (('C','E',''),('D','F','PR_'))


def inputs():
    plan = json.loads((HERE/'protocol.json').read_text())
    base = protocol()
    expected = dict(agents=B, passes=list(PASSES), main_passes=MAIN,
                    platforms=list(PLATFORMS), targets=list(TARGETS),
                    matched_clips=list(K.values()), draws_per_random_k=DRAWS,
                    test_seeds_inclusive=base['seed_ranges_inclusive']['a4_test'],
                    a1_protocol_sha256=sha256((HERE.parent/'a1/protocol.json').read_bytes()).hexdigest(),
                    a3_models_sha256=sha256((MODELS/'models.json').read_bytes()).hexdigest())
    for k,v in expected.items():
        if plan[k]!=v:
            raise ValueError('A4 protocol mismatch for '+k)
    a,b = plan['test_seeds_inclusive']
    return plan,range(a,b+1),base['rr_gain'],frozen(MODELS)


def second(seed,platform,gain,policies):
    """C/E share RR paths and D/F share PR paths. Each gets its own clip controls."""
    fields,actions = {},[]
    base = route(seed,platform,'Base',passes=MAIN)
    check_path(base,platform,MAIN)
    mass = evaluate(base,on_mold(base,'cylinder'),[])[1]
    fields['Base'] = [mass]*len(TARGETS)
    zero = reactive(TARGETS[0],gain).contrast
    for target in TARGETS:
        rr = reactive(target,gain)
        c = run_path(seed,platform,rr)
        d,(eligible,changed) = reroute(seed,platform,rr,policies['PR'])
        if not np.array_equal(c.times,d.times) or not np.array_equal(c.times,base.times):
            raise ArithmeticError('Changed exogenous clock')
        for h,(reference,predictive,prefix) in zip((c,d),BRANCHES):
            mold = on_mold(h,'cylinder')
            identity = path_id(h)
            rj = coupled_rj(c,h,rr.contrast) if prefix else clip_ids(c,'RJ',target)
            rnd = coupled_rj(c,h,zero) if prefix else clip_ids(c,'random')
            pj = rejoin(h,rr.contrast,rj,policies['PJ'])
            if target==TARGETS[0] and rj!=rnd:
                raise ArithmeticError('Uniform target changed the coin tape')
            def add(condition,ids,pj_changed=0):
                fields.setdefault(condition,[]).append(evaluate(h,mold,ids)[1])
                actions.append(dict(seed=seed,platform=platform,target=target,condition=condition,
                    path=identity,crossings=len(h.contacts),clips=len(ids),
                    pr_eligible=eligible if prefix else 0,pr_changed=changed if prefix else 0,
                    pj_changed=pj_changed))
            add(reference,rj)
            add(predictive,pj,len(set(pj)^set(rj)))
            add(prefix+'NoJoin',[])
            add(prefix+'Random30',rnd)
            for n,ids in enumerate(paired_random(h,len(pj),DRAWS)):
                add(prefix+'RandomK'+str(n),ids)
    scores = [dict(seed=seed,platform=platform,condition=name,**performance(group))
              for name,group in fields.items()]
    return scores,actions,np.asarray(list(fields.values()))


def block(args):
    seed,gain,policies = args
    one,events = simulate(seed)
    two,actions,masses = [],[],[]
    for platform in PLATFORMS:
        rows,log,values = second(seed,platform,gain,policies)
        two.extend(rows)
        actions.extend(log)
        masses.extend(values)
    return one,events,two,actions,labels((seed,gain)),np.asarray(masses)


def run(dest,workers):
    plan,seeds,gain,policies = inputs()
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'protocol.json').exists():
        raise FileExistsError('Completed run exists. Use check or choose a fresh output directory.')
    tables = {k:[] for k in TABLES}
    shares = []
    seed = None
    try:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(block,((s,gain,policies) for s in seeds))
            for i,seed in enumerate(seeds,1):
                result = next(results)
                for rows,batch in zip(tables.values(),result[:-1]):
                    rows.extend(batch)
                shares.append(result[-1])
                if i%50==0:
                    print(f'{i}/{len(seeds)} paired seeds',flush=True)
        for key,values in tables.items():
            pd.DataFrame(values).to_csv(dest/(key+'.csv'),index=False)
        # Index order matches study_ii.csv, then target order from the protocol.
        np.save(dest/'shares.npy',np.concatenate(shares))
        (dest/'failure.json').unlink(missing_ok=True)
        (dest/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    except Exception as exc:
        (dest/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(exc)))+'\n')
        raise
