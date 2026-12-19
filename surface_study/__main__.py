"""Reproduce the cylinder targets and the reactive-policy experiments."""
import argparse
import json
from pathlib import Path
from .target_design import survey, freeze, verify
from .validation import finish, check
from .benchmark import benchmark


def main():
    parser = argparse.ArgumentParser(prog='python3 -m surface_study')
    commands = parser.add_subparsers(dest='cmd', required=True)
    run = commands.add_parser('targets', help='Survey, freeze and verify the continuous targets')
    run.add_argument('dest', type=Path, help='New directory for raw data and summaries')
    run.add_argument('--workers', type=int, default=6)
    verify_cmd = commands.add_parser('check', help='Check the included tables or a full run')
    verify_cmd.add_argument('dest', nargs='?', type=Path)
    figures = commands.add_parser('figures', help='Rebuild the current study figures from the included tables')
    figures.add_argument('--save-notebook', action='store_true')
    study = commands.add_parser('study0',help='Run calibration and validation only')
    study.add_argument('dest',type=Path)
    study.add_argument('--workers',type=int,default=8)
    zero = commands.add_parser('check-study0',help='Audit the current Study 0 run')
    zero.add_argument('dest',nargs='?',type=Path)
    phase = commands.add_parser('phase-b',help='Run the registered calibration and material experiments')
    phase.add_argument('dest',type=Path,help='New directory for all Phase B data')
    phase.add_argument('--workers',type=int,default=6)
    audit = commands.add_parser('check-b',help='Check the published tables or audit a full Phase B run')
    audit.add_argument('dest',type=Path,nargs='?')
    test = commands.add_parser('phase-c',help='Train, freeze and evaluate on the registered seed blocks')
    test.add_argument('dest',type=Path)
    test.add_argument('--workers',type=int,default=8)
    test.add_argument('--resume',action='store_true',help='Resume verified test chunks after interruption')
    verify_c = commands.add_parser('check-c',help='Verify published results or audit a full three-study run')
    verify_c.add_argument('dest',type=Path,nargs='?')
    phase.add_argument('--from-study0',action='store_true',help='Develop from a verified nine-cell Study 0 directory')
    args = parser.parse_args()
    try:
        if args.cmd in ('study0','check-study0','phase-b','check-b'):
            from . import nine
            if args.cmd.startswith('check'):
                result = nine.check(args.dest,require_dev=args.cmd=='check-b')
            elif args.cmd=='phase-b' and args.from_study0:
                result = nine.develop(args.dest,args.workers)
            else:
                result = nine.run(args.dest,args.workers,development=args.cmd=='phase-b')
            print(json.dumps(result,indent=2))
        elif args.cmd in ('phase-c','check-c'):
            from . import phase_c
            result = (phase_c.run(args.dest,args.workers,args.resume) if args.cmd=='phase-c'
                      else phase_c.check(args.dest))
            print(json.dumps(result,indent=2))
        elif args.cmd == 'targets':
            if args.workers < 1:
                parser.error('Choose a positive worker count')
            survey(args.dest, args.workers)
            print('Locked', freeze(args.dest)['selected'], flush=True)
            verify(args.dest, args.workers)
            benchmark(args.dest)
            finish(args.dest)
            print(json.dumps(check(args.dest), indent=2))
        elif args.cmd == 'check':
            print(json.dumps(check(args.dest), indent=2))
        else:
            from .figures import render
            from . import nine, nine_figures, phase_c, phase_c_figures
            check()
            nine.check(require_dev=True)
            phase_c.check()
            nine_figures.render()
            nine_figures.joining()
            phase_c_figures.render()
            render(save_notebook=args.save_notebook)
    except (OSError, KeyError, ValueError, ArithmeticError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
