"""Run or audit the held-out experiments. No fitting or model selection."""
import argparse
import json
from pathlib import Path

from .simulate import inputs, run, second, simulate, PLATFORMS
from .analysis import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='action',required=True)
    start = cmds.add_parser('run',help='Simulate all paired seeds, then verify and summarize')
    start.add_argument('dest',type=Path)
    start.add_argument('--workers',type=int,default=5)
    cmds.add_parser('check').add_argument('dest',type=Path)
    replay = cmds.add_parser('replay',help='Replay both studies on one test seed')
    replay.add_argument('seed',type=int)
    replay.add_argument('platform',choices=PLATFORMS)
    a = parser.parse_args()
    if a.action=='replay':
        _,seeds,gain,policies = inputs()
        if a.seed not in seeds:
            parser.error('Choose an A4 test seed')
        one,_ = simulate(a.seed)
        two,_,_ = second(a.seed,a.platform,gain,policies)
        print(json.dumps(dict(study_i=[r for r in one if r['platform']==a.platform],
                              study_ii=two),indent=2))
        return
    if a.action=='run':
        if a.workers<1:
            parser.error('workers must be positive')
        run(a.dest,a.workers)
    try:
        print(json.dumps(check(a.dest),indent=2))
        (a.dest/'check_failure.json').unlink(missing_ok=True)
    except Exception as exc:
        if a.dest.is_dir():
            (a.dest/'check_failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n')
        raise


if __name__=='__main__':
    main()
