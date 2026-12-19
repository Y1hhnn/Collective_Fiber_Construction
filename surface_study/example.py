"""Replay one paired test case with the published reactive and predictive policies."""
import argparse
import json

import pandas as pd

from . import formal, nine, phase_c, prediction
from .policy import LinearWeights


def replay(seed, target):
    weights = LinearWeights(**json.loads((nine.PUBLISHED / "frozen.json").read_text())["weights"])
    selected = json.loads((phase_c.PUBLISHED / "models.json").read_text())
    models = {key: prediction.Policy(**item) for key, item in selected["models"].items()}
    scores = pd.read_csv(phase_c.PUBLISHED / "scores.csv.gz")
    reference = scores[(scores.seed == seed) & (scores.target == target)]
    if reference.empty:
        raise ValueError("Choose a published test seed and target.")
    reference = reference.set_index(["platform", "condition"]).sw
    rows = []
    for platform in ("fixed", "mobile"):
        for code, name in (("C3", "Reactive baseline"), ("PR", "Predictive routing"),
                           ("PJ", "Predictive joining"), ("PR+PJ", "Combined prediction")):
            routing = formal.Decision("PR", models["PR"] if "PR" in code else None)
            joining = formal.Decision("PJ", models["PJ"] if "PJ" in code else None)
            path = prediction.route(seed, platform, target, "C", weights, decide=routing)
            clips = prediction.join(path, target, "C", weights, decide=joining)
            error = prediction.score(path, target, clips)
            if not abs(error - reference.loc[platform, code]) < 1e-10:
                raise ValueError(f"Score mismatch for {platform}, {name}")
            rows.append((platform.title(), name, len(path.contacts), len(clips), error))
    return pd.DataFrame(rows, columns=["Platform", "Controller", "Crossings", "Clips", "Error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=500060000, help="Test seed, 500060000 through 500061519")
    parser.add_argument("--target", choices=[f"T{i}" for i in range(1, 7)], default="T2")
    args = parser.parse_args()
    print(f"Test seed {args.seed}, target {args.target}")
    print(replay(args.seed, args.target).to_string(index=False))
    print("All eight simulated errors match the published scores.")
