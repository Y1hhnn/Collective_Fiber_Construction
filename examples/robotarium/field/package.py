"""Package verified *local* outputs only. Never include a returns folder's contents."""

import csv
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from build import ROOT, HERE, build
from review import observation, read, report, SIZES


def prepare(root):
    manifest = build(root / "submit")
    files = [root / "manifest.json"]
    for name in ("review.py", "simulate.py", "Robotarium_A5.ipynb", "START_HERE.md"):
        files.append(root / name)
        shutil.copyfile(HERE / name, root / name)
    (root / "returns").mkdir(exist_ok=True)
    doc = (root / "START_HERE.md").read_text()
    description = doc.split("**Description**")[1].strip().split("\n")[0]
    titles = [line[2:] for line in doc.splitlines() if line.startswith("- F0")]
    if len(titles) != len(manifest):
        raise ValueError("Check experiment titles")
    register = root / "experiment_register.csv"
    # Preserve any copy of a user's existing register. Archive only an empty template.
    empty = root / "check" / "experiment_register.csv"
    empty.parent.mkdir(exist_ok=True)
    with empty.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "script",
                "title",
                "description",
                "robots",
                "estimated_seconds",
                "seed",
                "observation",
                "sidestep",
                "passes",
                "experiment_id",
                "date_utc",
                "actual_order",
                "status",
                "notes",
            ]
        )
        for row, title in zip(manifest, titles):
            fpy = root / "submit" / row["script"]
            files.append(fpy)
            doc = doc.replace("`" + fpy.name + "`", "[" + fpy.name + "](submit/" + fpy.name + ")")
            w.writerow(
                [
                    fpy.name,
                    title,
                    description,
                    4,
                    120 if row["passes"] == 2 else 360,
                    row["seed"],
                    row["observation"],
                    row["sidestep"],
                    row["passes"],
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
            folder = root / "simulation" / fpy.stem
            m, d = read(folder)
            if (
                m["source"] != "local_simulation"
                or m["case"] != fpy.stem
                or observation(m) != row["observation"]
                or any(row[k] != m[k] for k in ("seed", "build", "sidestep", "passes", "segments"))
            ):
                raise ValueError("Wrong reference for " + fpy.name)
            meta = folder / "meta.json"
            if json.loads(meta.read_text()) != m:
                raise ValueError("Metadata backup mismatch")
            files.extend([meta, folder / "run_info.npy"])
            files.extend(
                folder / (name + ("_array" if name in SIZES else "") + ".npy") for name in d
            )
    if not register.exists():
        shutil.copyfile(empty, register)
    (root / "START_HERE.md").write_text(doc)
    rows, errors = report(root / "simulation", root / "check")
    if len(rows) != 5 or errors or any(r["audit"] != "ok" for r in rows):
        raise ValueError("Check the five simulation logs before packaging")
    for name in ["summary.csv", "passes.csv"]:
        target = root / ("simulation_" + name)
        shutil.copyfile(root / "check" / name, target)
        files.append(target)
    return files, empty


def archive(root, files, empty):
    path = root.parent / "Robotarium_A5.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for file in files:
            z.write(file, "Robotarium_A5/" + file.relative_to(root).as_posix())
        z.write(empty, "Robotarium_A5/experiment_register.csv")
        z.writestr("Robotarium_A5/returns/", "")
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("CRC failure")
    print(path)


if __name__ == "__main__":
    root = ROOT / "rerun/robotarium"
    archive(root, *prepare(root))
