# Reproducing the cylinder study

The repository includes the simulation, the selected controllers, and the numerical results used in the current analysis. You can replay an individual build or recompute the main contrasts without training a model. A complete rerun also generates raw event logs and counterfactual labels.

## Environment

Run the commands from the repository root after installing [requirements.txt](requirements.txt) in a virtual environment. The reference environment used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, pandas 2.3.0 and Matplotlib 3.9.4. For parallel work, limit each worker to one numerical library thread.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Inspect the results

```bash
python -m surface_study.example --target T2 --seed 500060000
python -m surface_study check
python -m surface_study check-b
python -m surface_study check-c
python -W error -m unittest discover -s surface_study -t .
```

The example uses the same seed on Fixed and Mobile and checks each simulated error against [scores.csv.gz](surface_study/data/three/scores.csv.gz). The target identifiers are the keys in [targets.json](surface_study/config/targets.json).

| Mean midplane radius | Uniform | Single Helix | Double Helix |
|---|---|---|---|
| 0.60R | T1 | T2 | T3 |
| 0.75R | T4 | T5 | T6 |

Here R is the mold radius. Each helix has one radial maximum per cross section. The number of turns describes how far that maximum rotates between the two rings.

| Command | What it verifies |
|---|---|
| `check` | Target selection, the independent probe results and the scoring grid |
| `check-b` | The shared policy, its calibration inputs, held-out validation and development summaries |
| `check-c` | The model inputs, selected thresholds, score coverage and paired estimates for the formal test set |

The formal evaluation contains 1,520 seeds × 2 platforms × 6 targets × 26 conditions, or **474,240 scores**. Scores sharing a seed form a paired set. For each contrast, I took differences within each platform and target, averaged them within each seed, and used the seed-level differences for inference. Positive gains indicate less error under the treatment. The three Holm families contain 9 history and joining contrasts, 7 prediction contrasts and 21 pattern and radius contrasts.

## Rebuild the figures

```bash
python -m surface_study figures --save-notebook
```

This checks the included data, renders the development and test panels, and refreshes the embedded outputs in [Figures.ipynb](Figures.ipynb). Omit `--save-notebook` to regenerate the PNGs alone. The notebook separates target screening and calibration from the held-out results.

## Run the full simulation

These commands are independent entry points. Each writes to a fresh directory. The formal study reads the frozen calibration in [data/nine](surface_study/data/nine/) so that a local calibration run cannot silently change the evaluation.

```bash
mkdir -p rerun
python -m surface_study targets rerun/targets --workers 4
python -m surface_study check rerun/targets

python -m surface_study phase-b rerun/calibration --workers 4
python -m surface_study check-b rerun/calibration

python -m surface_study phase-c rerun/evaluation --workers 4
python -m surface_study check-c rerun/evaluation
```

The full evaluation trains on 1,024 seeds, selects intervention thresholds on 128 more and evaluates 1,520 held-out seeds. It can take substantially longer than the checks. After an interrupted run has written `evaluation.json`, resume with `python -m surface_study phase-c rerun/evaluation --workers 4 --resume`. The runner validates saved chunks before reusing them.

## Reading the implementation

| Stage | Source | Role |
|---|---|---|
| Winding | [geometry.py](surface_study/geometry.py), [policy.py](surface_study/policy.py) | Schedule asynchronous moves, select directions and evaluate crossings |
| Release | [density.py](surface_study/density.py), [release.py](surface_study/release.py) | Merge clipped points and solve for equilibrium between the anchor rings |
| Scoring | [targets.py](surface_study/targets.py), [metrics.py](surface_study/metrics.py) | Construct the target distributions and compare projected cross sections |
| Calibration | [nine.py](surface_study/nine.py), [nine_plan.py](surface_study/nine_plan.py) | Weight all 108 platform, target, history and joining combinations equally |
| Prediction | [prediction.py](surface_study/prediction.py), [training.py](surface_study/training.py) | Replay a single changed decision, fit two ridge models and select thresholds |
| Evaluation | [formal.py](surface_study/formal.py), [inference.py](surface_study/inference.py) | Run paired controls and estimate effects across seeds |

[The evaluation plan](surface_study/data/three/plan.json) records the feature order, seed ranges and baseline. [The selected models](surface_study/data/three/models.json) contain the coefficients and thresholds. [The evaluation manifest](surface_study/data/three/evaluation.json) records the exact source files used to generate the scores. Editing those files invalidates the corresponding reproducibility checks.
