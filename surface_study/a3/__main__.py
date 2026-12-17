"""Run A3 stages in order. Apply reads frozen models, check never refits them."""
import argparse
import json
from pathlib import Path

from .sampling import generate,config,seeds
from .fit import fit,frozen
from .analysis import apply,check
from .rollout import closed
from .trials import PLATFORMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='action',required=True)
    for name in ('run','sample','fit','apply','check'):
        stage = cmds.add_parser(name)
        stage.add_argument('dest',type=Path)
        stage.add_argument('--workers',type=int,default=5)
    replay = cmds.add_parser('replay',help='Run the frozen policies on one validation seed')
    replay.add_argument('seed',type=int)
    replay.add_argument('platform',choices=PLATFORMS)
    replay.add_argument('--models',type=Path,default=Path(__file__).resolve().parents[1]/'data/a3')
    a = parser.parse_args()
    if a.action=='replay':
        if a.seed not in seeds('validate'):
            parser.error('Choose a seed in the A3 validation block')
        cfg = config()
        rows,_ = closed((a.seed,a.platform,cfg['gain'],frozen(a.models),cfg['random_k_draws']))
        print(json.dumps(rows,indent=2))
        return
    if a.workers<1:
        parser.error('workers must be positive')
    if a.action in ('run','sample'):
        generate(a.dest,a.workers)
    if a.action in ('run','fit'):
        fit(a.dest,a.workers)
    if a.action in ('run','apply'):
        apply(a.dest,a.workers)
    if a.action in ('run','apply','check'):
        print(json.dumps(check(a.dest),indent=2))


if __name__=='__main__':
    main()
