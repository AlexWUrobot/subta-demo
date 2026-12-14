# SUBTA demo: supported bimanual teleoperation for structured assembly

A self-contained, runnable re-implementation of the ideas in

> X. Liu, P. Baskaran, S. Manschitz, W. Ma, D. Ruiken, S. Li, S. Iba,
> **"SUBTA: A Framework for Supported User-Guided Bimanual Teleoperation in Structured Assembly"**,
> ICRA 2026. [arXiv:2603.10459](https://arxiv.org/abs/2603.10459)

This is an unofficial demo for learning purposes. It is not the authors' code. The real system
runs on a bimanual robot with VR (HTC Vive Pro Eye) and ArUco tracking. Here, everything runs in a
lightweight kinematic tabletop simulator with a scripted "human" operator, so you can see how each
module works and how they interact.

![final assemblies under the three modes](docs/horse_compare.png)

## What the paper proposes, and where it is in this repo

SUBTA keeps the human in control and adds three levels of support:

| Paper | Idea | Code |
|---|---|---|
| Sec. III-A | **Task and intention estimation.** A GNN over the hands and blocks. The adjacency matrix is learned with self-attention, `A = (Attn + Attnᵀ)/2` (Eq. 1). Graph convolutions `Z = A F W` (Eq. 2). Heads: task (sigmoid) plus left/right hand action (9 classes), with a velocity branch from a 3-layer transformer. Inputs are 3 s windows at 20 Hz. | [`subta/intent/model.py`](subta/intent/model.py), [`scripts/train_intent.py`](scripts/train_intent.py) |
| Sec. III-B, Table I | **Scene graph.** Nodes are blocks (raw pose). Edges connect blocks that are in contact or at the same height. Edge attributes are `[ori w.r.t. parent, ori w.r.t. front, pos w.r.t. parent, pos w.r.t. neighbour]`, built by a rule-based heuristic `h`. | [`subta/scene_graph.py`](subta/scene_graph.py) |
| Sec. III-B, Eq. 4, Fig. 3 | **GED planner.** Graph edit distance between the current and goal graph (node, edge and attribute edits). The next goal node is chosen by BFS. Its target pose comes from the goal relative transform applied to an already-placed anchor block. One task can have several goal graphs (mirror images). | [`subta/ged.py`](subta/ged.py), [`subta/planner.py`](subta/planner.py), [`subta/tasks.py`](subta/tasks.py) |
| Sec. III-C, Table II | **Motion support.** Nine context-dependent behaviours (Approach / Snap to / Align with Object, Grasp, Align with / Unsnap / Approach / Snap to Surface, Release). A state machine runs them, with thresholds δ1, δ2, δ3 and feedback cues. | [`subta/behavior.py`](subta/behavior.py) |
| Sec. IV-C, Table V | **User study.** M1 is standard teleoperation, M2 is motion support only, M3 is full SUBTA. Metrics are success, time, progress, and pose error relative to the first placed (anchor) block. | [`subta/simulate.py`](subta/simulate.py), [`scripts/run_study.py`](scripts/run_study.py) |

## Quick start

```bash
pip install numpy matplotlib          # core demo
pip install torch scipy pytest        # optional: intent model, p-values, tests

# 1) Watch one SUBTA trial: planner output and behaviour transitions
python scripts/demo.py --task horse --mode M3

# 2) Same scene under M1 / M2 / M3, saved as a picture
python scripts/demo.py --task horse --compare --seed 3 --plot docs/horse_compare.png

# 3) Simulated within-subject user study (12 participants x 6 tasks x 3 modes, ~10 s)
python scripts/run_study.py --participants 12

# 4) Train and evaluate the intent estimator against a naive 1-D CNN baseline (CPU, a few minutes)
python scripts/train_intent.py --subjects 12 --test-subjects 3 --epochs 20

# tests
python -m pytest -q tests
```

Example excerpt from `demo.py`, M3 on the arch task:

```
[t=  7.05s] plan: GED=6, next goal node g2 at (+0.048, +0.048, +0.055) [Stand, anchor B3]
   R:    1 Approach Object -> 2 Snap to Object     (B4 at 4.7 cm < d1)  [feedback: object highlight]
   R:     2 Snap to Object -> 3 Align w/ Object    (snap done)
   R:    3 Align w/ Object -> 4 Grasp Object       (button)  [feedback: haptic click]
   R:       4 Grasp Object -> 5 Align w/ Surface   (grasped, on plane)  [feedback: plane highlight]
   R:   5 Align w/ Surface -> 6 Unsnap Surface     (lifted > d2)
   R:     6 Unsnap Surface -> 7 Approach Surface   (unsnap done)
   R:   7 Approach Surface -> 8 Snap to Surface    (near planner target < d3)  [feedback: plane highlight]
   R:    8 Snap to Surface -> 9 Release Object     (fingers opened)
   R: placed B4 for goal node g2: err 0.5 cm, 0.4 deg
```

## Results of the simulated study

These come from `scripts/run_study.py --participants 12`. Error means include blocks that toppled,
so M1 and M2 have heavy tails.

| Mode | Time (s) | Success | Progress | Pos. err (m) | Ori. err (deg) |
|---|---|---|---|---|---|
| M1 standard teleop | 29.3 | 43.1 % | 61.5 % | 0.042 | 13.2 |
| M2 motion support only | 27.5 | 52.8 % | 65.3 % | 0.045 | 11.6 |
| M3 SUBTA | 27.2 | 100 % | 100 % | 0.005 | 1.0 |

For reference, the paper's real user study (Table V) reports success of 55.6 / 69.7 / 75.0 % and
position error of 0.033 / 0.021 / 0.016 m for M1 / M2 / M3. The simulator only reproduces the trend.
Absolute numbers depend on the operator model in `OperatorModel`, and the scripted operator has no
fatigue, learning or real perception. M3 reaches 100 % here because the simulated operator always
follows the digital-twin hint.

Why the modes differ in the simulator:

- **M1:** the operator's placement has perception noise (depth error, tilt, yaw). Releasing a block
  in the air or tilted makes it slide a little. There is an occasional cognitive slip, such as the
  wrong side or a 90° rotation. Bridging blocks topple when their centre of mass is not supported.
- **M2:** snapping removes grasp error, tilt and drop height, and aligns yaw to the support. It does
  not know where the block should go, so x/y errors and slips remain.
- **M3:** the GED planner shows the next target, which makes slips rare. Snap to Surface drives the
  block onto the planner target, which is computed from tracked poses (σ = 3 mm, 1°), so small
  errors remain.

## Intent estimator

`scripts/train_intent.py` generates demonstrations with the simulator and holds out whole simulated
"subjects", similar to the paper's leave-one-subject-out protocol. It reports macro F1 for the
left-hand action, right-hand action and task heads, next to the naive 1-D CNN baseline from
Table III. Labels follow the paper: Idle, Pick-up, Withdraw, Stand, Lie, Side-lie, Stand-OB,
Lie-OB, Side-lie-OB.

One run on CPU took about 3 minutes, with 3983 training windows from 9 subjects and 1454 test
windows from 3 held-out subjects:

| Model | Action (L) | Action (R) | Task |
|---|---|---|---|
| Naive 1-D CNN | 51.40 | 52.34 | 66.47 |
| Ours (attention-adjacency GNN) | 53.22 | 50.85 | **73.29** |

The graph model helps most on task recognition, which depends on the spatial relations between
blocks. Per-hand action recognition is roughly on par with the baseline. This matches the paper,
where the proposed model was on par with the HAR-Transformer baseline. Synthetic labels change
quickly, every 1–2 s, so action F1 is limited by the window-end labelling.

The behaviour controller consumes an `intent` signal (`"pick"` / `"place"`). In the simulator it
comes from the scripted operator's ground truth. You can wire it to the trained network through
`OperatorInput.intent`.

## Simplifications

- The block size is not given in the paper. This demo uses 12 × 4 × 2.4 cm blocks.
- Task geometries (arch, horse, snake, frame, tuningfork, tower) are reconstructions inspired by
  Fig. 2 and Fig. 4, not the exact paper layouts.
- The scene-graph heuristic `h` and the target-pose heuristic follow the text, but thresholds such
  as the contact tolerance and the centre tolerance are my own choices.
- The GED is computed exactly by enumerating node correspondences, which is feasible for five or
  fewer blocks, with unit edit costs.
- There is no robot arm. The end effector is a free-floating SE(3) frame and the "physics" is a
  settle-and-topple rule. "Nullspace motion" in Align with Object is represented by locking the
  end-effector pose.
- The intent network follows the paper's description (tAPE, attention adjacency, two graph
  convolutions, a 32-unit layer, three heads, focal loss plus weighted BCE). Its hyperparameters
  beyond what the paper states are guesses.

## Layout

```
subta/
  geometry.py      SE(3) helpers, discrete resting poses, box symmetry canonicalisation
  scene_graph.py   heuristic h, Table I edge attributes, stability check
  tasks.py         goal structures, goal graphs (incl. mirrored)
  ged.py           exact graph edit distance with the optimal node mapping
  planner.py       GED planner, next target pose from an anchor
  behavior.py      Table II state machine for modes M1/M2/M3
  world.py         tabletop world: spawn, grasp, release / settle / topple
  simulate.py      scripted operator, closed-loop trial, paper metrics
  intent/          intent GNN, naive CNN baseline, synthetic dataset
scripts/           demo.py, run_study.py, train_intent.py
tests/             unit and integration tests
```
