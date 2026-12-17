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
    ("F00_Pilot_253003", 253003, True, 2),
    ("F01_Yield_253001", 253001, True, 12),
    ("F02_Wait_253001", 253001, False, 12),
    ("F03_Wait_253004", 253004, False, 12),
    ("F04_Yield_253004", 253004, True, 12),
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


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    template = (HERE / "mission.py.in").read_text()
    code = template.replace("# INSERT_A5_CONTROLLER", controller())
    build_id = hashlib.sha256(code.encode()).hexdigest()[:16]
    rows = []
    for name, seed, allow, passes in CASES:
        config = f'CASE = "{name}"\nSEED = {seed}\nYIELD = {allow}\nPASSES = {passes}'
        source = code.replace("# INSERT_CASE", config + f'\nBUILD = "{build_id}"')
        file = dest / (name + ".py")
        compile(source, file.name, "exec")
        file.write_text(source)
        rows.append(
            dict(
                script=file.name,
                build=build_id,
                seed=seed,
                sidestep=allow,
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
