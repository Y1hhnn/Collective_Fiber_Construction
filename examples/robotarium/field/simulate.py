"""Run the single-file submissions locally using rps. Never contacts Robotarium."""

from pathlib import Path
import argparse
import importlib.util
import os
import time


def simulate(script, base, show):
    spec = importlib.util.spec_from_file_location("field_trial", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dest = base / script.stem
    dest.mkdir(parents=True, exist_ok=False)
    original = Path.cwd()
    try:
        os.chdir(dest)
        info = mod.run(show=show, realtime=show, source="local_simulation")
        print(script.stem, info["status"], info["recorded_segments"], flush=True)
    finally:
        os.chdir(original)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scripts", type=Path, nargs="+")
    ap.add_argument("--show", action="store_true", help="Real-time animation, as in HW3")
    ap.add_argument("--out", type=Path, default=Path("sim_" + time.strftime("%Y%m%d_%H%M%S")))
    args = ap.parse_args()
    for file in args.scripts:
        simulate(file.resolve(), args.out.resolve(), args.show)
