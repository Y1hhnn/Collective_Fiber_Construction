# Collective Fiber Construction

**Reactive and Predictive Stigmergy in Collective Fiber Construction**

Yihan Zhao · Cornell University · MAE 6870, Engineering Collective Intelligence · Fall 2026

Four robots wind continuous fibers around a cylindrical mold without exchanging messages. Each robot can sense nearby deposits and clip its fiber to a neighbor's fiber at a crossing. When the mold comes out, the fibers straighten between constraints. A decision at one crossing can change the shape of the entire network.

**Can a robot improve the released structure by predicting the consequences of a single turn or clip?** I tested this question in simulation across two reach constraints, six target distributions and 1,520 paired test seeds.

[Explore the figures](Figures.ipynb) · [Reproduce the experiments](REPRODUCING.md) · [Inspect the test results](surface_study/data/three/)

![Six target surfaces. Each row fixes the mean midplane radius and compares a uniform profile with one and two helical turns.](surface_study/data/Targets.png)

The surfaces show the **target mean radius**, with indigo indicating inward displacement and red indicating outward displacement from the mean at each height. Single Helix and Double Helix describe one or two turns of the same radial pattern. The targets also prescribe how widely material should spread around each surface.

## Replay one test case

The example runs the simulator with the saved controller weights and compares eight released shapes with the recorded scores. It uses the first test seed and the Single Helix target at a mean midplane radius of 0.60 times the mold radius.

```bash
git clone https://github.com/Y1hhnn/Collective_Fiber_Construction.git
cd Collective_Fiber_Construction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m surface_study.example
```

For this seed, the mobile reactive controller installs 105 clips and reaches an error of 0.081701. Predictive routing changes the path, and the error increases to 0.101606. This example illustrates why I compared the controllers across paired seeds.

## How the robots build

1. **Route.** Each robot moves one axial band and one circumferential slot per step. A fixed robot must stay within six slots of its base. A mobile robot can travel around the full circumference. The reactive controller scores feasible directions using the target, nearby material, heading and progress along the current pass.
2. **Join.** When a robot reaches a crossing, it can clip the two fibers together. The decision depends on the desired contraction, nearby clips, the local target gradient and the robot's position relative to its planned travel. Each accepted clip changes the evidence available at subsequent crossings.
3. **Predict.** I replayed sampled decisions with one action reversed, then let the robots respond to the new state. Two ridge regressions estimate the change in final error for routing and joining. Each predictor keeps the reactive decision when its estimate falls within the selected threshold.
4. **Release and score.** After 12 passes per robot, the simulator removes the mold, retains the two anchor rings and solves for equilibrium with the clipped points constrained together. It compares the released and desired distributions at 24 heights using sliced Wasserstein distance normalized by the mold radius.

## What changed after release?

Mean distribution error across the six designs and 1,520 test seeds is shown below. Lower values indicate a closer match. The pooled column weights the two platforms equally.

| Controller | Fixed | Mobile | Pooled |
|---|---:|---:|---:|
| Target only, reactive joining | 0.10985 | 0.16555 | 0.13770 |
| Self-history, reactive joining | 0.09346 | 0.12353 | 0.10849 |
| Full history, reactive baseline | 0.09449 | 0.09957 | 0.09703 |
| Predictive routing | 0.09469 | **0.09598** | 0.09534 |
| Predictive joining | **0.08942** | 0.10087 | 0.09515 |
| Combined prediction | 0.08964 | 0.09712 | **0.09338** |

Access to self and peer history reduced pooled error by **29.54%** relative to target-only routing. Peer history helped Mobile and slightly increased error on Fixed. Adding both predictors reduced pooled error by a further **3.76%**. The largest improvement on Fixed came from joining, while routing helped most on Mobile.

Lower distribution error did not guarantee that the requested helix survived release. On Mobile, the signed Single Helix amplitude fell from **28.5% to 9.1%** of the target with combined prediction. I therefore report both distribution error and pattern fidelity.

[Controller means](surface_study/data/three/performance.csv) · [Paired contrasts](surface_study/data/three/prediction.csv) · [Pattern response](surface_study/data/three/response.csv)

## Scope

This is a simulation study. Fixed and Mobile differ in circumferential reach. The model omits base travel costs, robot collisions, gravity, bending stiffness, friction and clip failure. The held-out seeds test repeatability on the same six designs used in development. Performance on unseen geometries remains open.
