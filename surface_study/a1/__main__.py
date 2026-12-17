"""Run Phase A1, check its archive, or replay any single baseline from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np

from .check import check
from .develop import develop
from .model import CONDITIONS, PLATFORMS, PASSES, TARGETS, performance, simulate
from .validate import protocol, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    full = sub.add_parser('run',help='Repeat development, validate frozen protocol and audit results')
    full.add_argument('dest',type=Path)
    full.add_argument('--workers',type=int,default=5)
    sub.add_parser('check',help='Audit an existing run').add_argument('dest',type=Path)
    replay = sub.add_parser('replay',help='Reconstruct the three designs under a single condition')
    replay.add_argument('seed',type=int)
    replay.add_argument('platform',choices=PLATFORMS)
    replay.add_argument('condition',choices=CONDITIONS)
    replay.add_argument('--passes',type=int,choices=PASSES,default=12)
    replay.add_argument('--out',type=Path,help='Optional per-target archive of paths, times, decisions and clips')
    args = parser.parse_args()
    cfg=protocol()
    if args.action=='replay':
        fields,logs={},{}
        for name in TARGETS:
            audit=[] if args.out else None
            h,ids,fields[name]=simulate(args.seed,args.platform,args.condition,name,
                                        passes=args.passes,gain=cfg['rr_gain'],audit=audit)
            if args.out:
                logs[name]=dict(uv=h.uv.tolist(),times=h.times.tolist(),contacts=[vars(c) for c in h.contacts],
                                clips=ids,decisions=audit,shares=fields[name].tolist())
        scores=performance(fields)
        print(json.dumps(scores,indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(json.dumps(dict(seed=args.seed,platform=args.platform,
                condition=args.condition,passes=args.passes,scores=scores,
                decision_columns='agent pass step time slot band seen allowed perturbed preferred ranks chosen'.split(),
                targets=logs),default=lambda o:o.item() if isinstance(o,np.generic) else str(o))+'\n')
        return
    if args.action=='run':
        if develop(args.dest,args.workers)!=cfg['rr_gain']:
            raise ValueError('Development failed to reproduce the frozen gain')
        run(args.dest,args.workers)
    print(json.dumps(check(args.dest),indent=2))


if __name__=='__main__':
    main()
