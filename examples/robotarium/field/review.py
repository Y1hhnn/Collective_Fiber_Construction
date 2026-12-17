"""Read extracted Robotarium bundles without executing user submissions. NumPy only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
SIZES = dict(
    vicon_pose=3,
    command=2,
    nominal_command=2,
    goal=2,
    state=8,
    imu_orientation=1,
    encoder=2,
    gyro=3,
    acc=3,
    mag=3,
)


def read(folder):
    folder = Path(folder)

    def load(name):
        return np.load(folder / (name + ".npy"), allow_pickle=False)

    if (folder / "run_info.npy").exists():
        m = json.loads(load("run_info").tobytes().decode("utf-8"))
    else:
        m = json.loads((folder / "meta.json").read_text())
    if m.get("schema") != "fiber-a5-field-v1" or m["N"] != 4:
        raise ValueError("Unknown experiment or array schema")
    data = {}
    for name, dim in SIZES.items():
        f = folder / (name + "_array.npy")
        if not f.exists() and name in ("imu_orientation", "encoder", "gyro", "acc", "mag"):
            continue
        x = load(name + "_array")
        if x.shape != (dim, 4, m["frames"]):
            raise ValueError(f"Truncated or mixed files in {folder} ({f.name})")
        data[name] = x
    for name in ("events", "attempts", "detours", "retreat", "clock", "safety"):
        x = load(name)
        k = len(m["columns"][name].split())
        if name in ("clock", "safety"):
            if x.shape != (k, m["frames"]):
                raise ValueError("Invalid " + name)
        elif x.ndim != 2 or x.shape[1] != k:
            raise ValueError("Invalid " + name)
        data[name] = x
    return m, data


def folders(root):
    root = Path(root)
    runs = {
        f.parent
        for pattern in ("run_info.npy", "meta.json", "vicon_pose_array.npy")
        for f in root.rglob(pattern)
        if not f.name.startswith("._")
    }
    return sorted(runs)


def observation(m):
    # The original full-history submissions predate the observation field.
    return m.get("observation", "FullHistory")


def trace_flags(m, d):
    """Replay measured arrivals and reservations independently of the submitted script."""
    mode = observation(m)
    if mode not in ("FullHistory", "MaskOld"):
        return {"unknown_observation"}
    flags = set()
    bands, loads = {}, {}
    radius = m["sense"]
    events = iter(d["events"])
    event = next(events, None)
    for a in d["attempts"]:
        tick, robot, k, x, z, dz = map(int, a[:6])
        while event is not None and event[0] <= tick:
            _, owner, j, u, v, du, dv = map(int, event[:7])
            bands.setdefault(min(v, v + dv), []).append((u + du / 2, owner, j // m["rows"]))
            event = next(events, None)
        band = min(z, z + dz)
        visible = [
            q
            for q, owner, p in bands.get(band, ())
            if abs(x - q) <= radius
            and not (mode == "MaskOld" and owner != robot and p < k // m["rows"])
        ]
        if len(visible) != a[10]:
            flags.add("trace_mismatch")
        choices = []
        for side, col in ((-1, 11), (1, 14)):
            if not 0 <= x + side <= m["cols"]:
                continue
            edge = (band, min(x, x + side), side * dz)
            load = loads.get(edge, 0)
            if a[col] != load:
                flags.add("load_mismatch")
            pressure = sum(1 - abs(x + side / 2 - q) / (radius + 1) for q in visible)
            if abs(pressure - a[col + 1]) > 1e-8:
                flags.add("trace_mismatch")
            preferred = int(side == a[9])
            score = 0 if a[8] else round(-pressure + m["inertia"] * preferred, 9)
            choices.append((-load, score, preferred, side, a[col + 2]))
            if a[-1] == side:
                loads[edge] = load + 1
        choices.sort(reverse=True)
        chosen = next((s for _, _, _, s, blocked in choices if not blocked), 0)
        if not choices or a[-2] != choices[0][3] or a[-1] != chosen:
            flags.add("ranking_mismatch")
    return flags


def check(m, d):
    """Reconstruct each arrival and the commanded wheel speeds from raw samples."""
    n, steps = m["frames"], m["recorded_segments"]
    if n < 1:
        raise ValueError("No pose samples")
    x, u, c = d["vicon_pose"], d["command"], d["clock"]
    ev, a = d["events"], d["attempts"]
    flags = []
    if (
        not np.array_equal(c[0], np.arange(n))
        or not np.allclose(c[1], c[0] * m["time_step"])
        or np.any(np.diff(c[2]) < 0)
    ):
        flags.append("bad_clock")
    if m["status"] == "checkpoint":
        flags.append("partial")
    elif m["status"] not in ("blocked", "complete"):
        flags.append(m["status"])
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        flags.append("nonfinite")
    if np.any(u[:, :, -1] != 0):
        flags.append("last_command_nonzero")
    if (
        np.max(abs(u[0]) + 0.055 * abs(u[1])) > m["wheel_cap_mps"] + 1e-8
        or abs(u[1]).max() > m["yaw_cap_radps"] + 1e-8
    ):
        flags.append("command_limit")
    if (
        np.nanmin(d["safety"][0]) < m["stop_separation_m"]
        or np.nanmin(d["safety"][1]) <= 0.135
        or np.nanmin(d["safety"][2]) < 0.07
    ):
        flags.append("clearance")
    if len(ev) != steps or (m["status"] == "complete") != (steps == m["segments"]):
        flags.append("completion_mismatch")
    for i in range(4):
        take = ev[ev[:, 1] == i]
        if len(take) != m["completed_per_robot"][i] or not np.array_equal(
            take[:, 2], np.arange(len(take))
        ):
            flags.append("nonsequential")
        if not len(take):
            continue
        start, finish = take[:, 7].astype(int), take[:, 0].astype(int)
        if np.any(start < 0) or np.any(finish >= n) or np.any(start >= finish):
            raise ValueError("Event outside sampled trajectory")
        slot, z, dx, dz = take[:, 3:7].T
        if (
            slot[0] != m["homes"][i]
            or z[0] != 0
            or not np.array_equal(slot[1:], (slot + dx)[:-1])
            or not np.array_equal(z[1:], (z + dz)[:-1])
            or np.any(np.abs(dx) != 1)
            or np.any(np.abs(dz) != 1)
            or np.any(np.diff(finish) <= 0)
        ):
            flags.append("path_discontinuity")
        gx = (slot + dx - m["cols"] / 2) * m["dx_m"]
        gy = m["bottom_m"] + (z + dz) * m["dy_m"]
        e = np.hypot(x[0, i, finish] - gx, x[1, i, finish] - gy)
        if not np.allclose(e, take[:, 8], atol=1e-8) or np.max(e) > m["epsilon_m"] + 1e-8:
            flags.append("arrival_error")
        accepted = a[(a[:, 1] == i) & (a[:, -1] != 0)][: len(take)]
        if not np.array_equal(accepted[:, 0], start) or not np.array_equal(accepted[:, -1], dx):
            flags.append("choice_mismatch")
    if not m["sidestep"] and len(d["detours"]):
        flags.append("unexpected_sidestep")
    for name in SIZES:
        if name not in d or not np.isfinite(d[name]).all():
            flags.append(name + "_missing")
    return sorted(set(flags) | trace_flags(m, d))


def summary(m, d):
    flags = check(m, d)
    x, c, ev, a = d["vicon_pose"], d["clock"], d["events"], d["attempts"]
    count = m["recorded_segments"]
    steps = np.linalg.norm(np.diff(x[:2], axis=2), axis=0)
    accepted = a[:, -1] != 0
    return dict(
        case=m["case"],
        source=m["source"],
        seed=m["seed"],
        observation=observation(m),
        sidestep=m["sidestep"],
        status=m["status"],
        audit="|".join(flags) or "ok",
        segments=count,
        target=m["segments"],
        fraction=count / m["segments"],
        nominal_s=c[1, -1],
        host_s=c[4, -1],
        max_host_gap_s=np.diff(c[2]).max(initial=0),
        p95_compute_ms=np.percentile(c[3], 95) * 1000,
        wait_attempts=int(sum(~accepted)),
        sidesteps=m["detours"],
        yield_robot_s=float(np.isin(d["state"][0], [3, 4, 5]).sum() * m["time_step"]),
        reroutes=int(sum(accepted & (a[:, -1] != a[:, -2]))),
        measured_path_m=steps.sum(),
        min_xy_m=np.nanmin(d["safety"][0]),
        min_offset_m=np.nanmin(d["safety"][1]),
        min_wall_m=np.nanmin(d["safety"][2]),
        max_wheel_mps=np.nanmax(d["safety"][3]),
        endpoint_p95_mm=np.percentile(ev[:, 8], 95) * 1000 if count else "",
        peak_endpoint_mm=np.max(ev[:, 8]) * 1000 if count else "",
        start_max_mm=np.max(np.linalg.norm(x[:2, :, 0] - np.asarray(m["init_poses"])[:2], axis=0))
        * 1000,
    )


def match(m, d, ref):
    # Align by sample index and robot ID, as in HW3. No spatial fitting.
    mr, dr = read(ref)
    if observation(m) != observation(mr):
        raise ValueError("Reference mismatch for observation")
    for k in (
        "build",
        "case",
        "seed",
        "sidestep",
        "passes",
        "time_step",
        "init_poses",
        "dx_m",
        "dy_m",
    ):
        if m[k] != mr[k]:
            raise ValueError("Reference mismatch for " + k)
    if mr["source"] != "local_simulation":
        raise ValueError("Reference must be a simulation")
    n = min(m["frames"], mr["frames"])
    delta = d["vicon_pose"][:2, :, :n] - dr["vicon_pose"][:2, :, :n]
    return (delta**2).sum(axis=(0, 1))


def table(file, rows):
    if rows:
        with file.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def report(root, out, refs=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result, by_robot, errors = [], [], []
    for path in folders(root):
        label = str(path.relative_to(root))
        try:
            m, d = read(path)
            row = dict(folder=label, **summary(m, d))
            row.update(common_frames="", mean_Esim_m2="", position_rms_m="")
            if refs is not None:
                err = match(m, d, Path(refs) / m["case"])
                row.update(
                    common_frames=len(err),
                    mean_Esim_m2=err.mean(),
                    position_rms_m=np.sqrt(err.mean() / 4),
                )
                np.savetxt(
                    out / ("comparison_%02d.csv" % (len(result) + 1)),
                    np.c_[np.arange(len(err)), d["clock"][1, : len(err)], err, np.sqrt(err / 4)],
                    delimiter=",",
                    header="tick,nominal_s,E_sim_m2,robot_rms_m",
                    comments="",
                )
            for i in range(4):
                ev = d["events"][d["events"][:, 1] == i]
                for p in range(m["passes"]):
                    events = ev[(ev[:, 2] // m["rows"]) == p]
                    by_robot.append(
                        dict(
                            folder=label,
                            case=m["case"],
                            robot=i,
                            pass_number=p + 1,
                            segments=len(events),
                            complete=len(events) == m["rows"],
                            last_tick=int(events[-1, 0]) if len(events) else "",
                            mean_error_mm=events[:, 8].mean() * 1000 if len(events) else "",
                        )
                    )
            print(label, m["status"], row["segments"], "/", row["target"], row["audit"])
            result.append(row)
        except (ValueError, KeyError, IndexError, OSError, EOFError) as exc:
            print("Check", label, str(exc))
            errors.append(dict(folder=label, error=str(exc)))
    table(out / "summary.csv", result)
    table(out / "passes.csv", by_robot)
    table(out / "unreadable.csv", errors)
    if not result:
        raise ValueError(
            "No readable runs. Extract each experiment's .npy files to its own directory."
        )
    return result, errors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=BASE / "returns")
    p.add_argument("--refs", type=Path, default=BASE / "simulation")
    p.add_argument("--out", type=Path, default=BASE / "analysis")
    p.add_argument("--no-reference", action="store_true")
    a = p.parse_args()
    rows, errors = report(a.root, a.out, None if a.no_reference else a.refs)
    if errors or any(row["audit"] != "ok" for row in rows):
        raise SystemExit("Inspect flagged or incomplete logs before comparison.")
