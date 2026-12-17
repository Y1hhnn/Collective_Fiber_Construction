"""Assemble one self-contained Python file per submission, without vendoring rps."""

import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = [
    # Run a short integration check before two counterbalanced pairs.
    ("F00_Pilot_253003", 253003, "FullHistory", 2),
    ("F01_Yield_253001", 253001, "FullHistory", 12),
    ("F02_MaskOld_253001", 253001, "MaskOld", 12),
    ("F03_MaskOld_253004", 253004, "MaskOld", 12),
    ("F04_Yield_253004", 253004, "FullHistory", 12),
]


def controller():
    """Share the tested A5 methods verbatim. Omit the obsolete coverage/clip code."""
    old = (HERE.parent / "Fiber7_planar_free.py").read_text()
    a5 = (ROOT / "surface_study/a5/planar.py").read_text()
    wanted = {
        "tape",
        "xy",
        "start_poses",
        "edge_for",
        "slots",
        "offset_sq",
        "side",
        "clash",
        "steer",
        "guard",
    }
    parts = []
    for node in ast.parse(old).body:
        if isinstance(node, ast.Assign):
            if any(
                n.id
                in {"W", "INERTIA", "B", "DT", "SCALE", "DX", "HOMES", "RESERVE", "EPS", "COLORS"}
                for n in ast.walk(node.targets[0])
                if isinstance(n, ast.Name)
            ):
                parts.append(ast.get_source_segment(old, node))
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            parts.append(ast.get_source_segment(old, node))
            wanted.remove(node.name)
        if isinstance(node, ast.ClassDef) and node.name == "Loom":
            parts.append("class Loom:")
            for fn in node.body:
                if fn.name in ("__init__", "current", "try_yield", "update", "leave"):
                    code = old.splitlines()[fn.lineno - 1 : fn.end_lineno]
                    # Sheet supplies the actual schedule. No old Setup or joint model on the floor.
                    code = [
                        s
                        for s in code
                        if not s.strip().startswith(
                            (
                                "self.cfg=Setup",
                                "self.clips=",
                                "self.contacts=",
                                "self.pairs=",
                                "self.anchors=",
                                "self.target_",
                                "self.origin=",
                                "# The same seed",
                            )
                        )
                    ]
                    parts.append("\n".join(code))
    assert not wanted
    sheet = next(n for n in ast.parse(a5).body if isinstance(n, ast.ClassDef) and n.name == "Sheet")
    parts.append(ast.get_source_segment(a5, sheet))
    return "\n\n".join(parts)


def masked_controller(code):
    """Specialize only the material input and telemetry. Preserve previously issued Full History files."""
    changes = [
        (
            "self.done[min(z,z+dz)].append(min(x,x+s)+.5)",
            "self.done[min(z,z+dz)].append((min(x,x+s)+.5, i, k//H))",
            1,
        ),
        (
            "[q for q in self.done[min(z,z+dz)] if abs(x-q)<=SENSE]",
            "visible_traces(self.done[min(z,z+dz)], i, p, x)",
            2,
        ),
        ('controller="A5 full-history M"', 'controller="A5 MaskOld", observation="MaskOld"', 1),
    ]
    for old, new, count in changes:
        if code.count(old) != count:
            raise ValueError("Check the controller and logger before exporting MaskOld")
        code = code.replace(old, new)
    # Shared by the actual decision and the pre-reservation logger.
    helper = """
def visible_traces(band, robot, current_pass, x):
    # A4 MaskOld uses the observer's pass index, not elapsed time.
    return [q for q, owner, deposited_pass in band
            if abs(x-q) <= SENSE and (owner == robot or deposited_pass >= current_pass)]

"""
    return code.replace("class Sheet(Loom):", helper + "class Sheet(Loom):")


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    template = (HERE / "mission.py.in").read_text()
    code = template.replace("# INSERT_A5_CONTROLLER", controller())
    variants = {"FullHistory": code, "MaskOld": masked_controller(code)}
    rows = []
    for name, seed, observation, passes in CASES:
        code = variants[observation]
        build_id = hashlib.sha256(code.encode()).hexdigest()[:16]
        config = f'CASE = "{name}"\nSEED = {seed}\nYIELD = True\nPASSES = {passes}'
        source = code.replace("# INSERT_CASE", config + f'\nBUILD = "{build_id}"')
        file = dest / (name + ".py")
        compile(source, file.name, "exec")
        file.write_text(source)
        rows.append(
            dict(
                script=file.name,
                build=build_id,
                seed=seed,
                sidestep=True,
                observation=observation,
                passes=passes,
                segments=4 * 24 * passes,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )
    (dest.parent / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "rerun/robotarium/submit"
    for item in build(out):
        print(item["script"])
