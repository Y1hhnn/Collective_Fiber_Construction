"""Reproduce Study I, audit an existing trial archive or plot its compact tables."""
import argparse
import json
from pathlib import Path

from .analysis import check
from .simulate import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    full = commands.add_parser('run',help='Run all A2 development seeds and check the results')
    full.add_argument('dest',type=Path)
    full.add_argument('--workers',type=int,default=5)
    commands.add_parser('check',help='Check raw trial files and regenerate summaries').add_argument(
        'dest',type=Path)
    plot = commands.add_parser('figure',help='Draw using contrasts.csv and temporal.csv')
    plot.add_argument('dest',type=Path)
    plot.add_argument('--out',type=Path)
    args = parser.parse_args()
    if args.action=='figure':
        from .figure import draw
        draw(args.dest,args.out or args.dest/'A2-Study-I.png')
        return
    if args.action=='run':
        if args.workers<1:
            parser.error('workers must be positive')
        run(args.dest,args.workers)
    elif not all((args.dest/name).exists() for name in ('protocol.json','scores.csv','interventions.csv')):
        parser.error('check requires a complete run. Use python3 -m surface_study.a2 run rerun/a2 first.')
    print(json.dumps(check(args.dest),indent=2))


if __name__=='__main__':
    main()
