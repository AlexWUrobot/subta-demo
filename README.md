# SUBTA demo: supported bimanual teleoperation for structured assembly

[![tests](https://github.com/AlexWUrobot/subta-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/AlexWUrobot/subta-demo/actions/workflows/tests.yml)

A self-contained, runnable re-implementation of the ideas in

> X. Liu, P. Baskaran, S. Manschitz, W. Ma, D. Ruiken, S. Li, S. Iba,
> **"SUBTA: A Framework for Supported User-Guided Bimanual Teleoperation in Structured Assembly"**,
> ICRA 2026. [arXiv:2603.10459](https://arxiv.org/abs/2603.10459)

This is an unofficial demo for learning purposes. It is not the authors' code. The real system
runs on a bimanual robot with VR (HTC Vive Pro Eye) and ArUco tracking. Here, everything runs in a
lightweight kinematic tabletop simulator with a scripted "human" operator, so you can see how each
module works and how they interact.

![SUBTA (M3) building the horse with the learned intent estimator](docs/horse_m3_learned.gif)

*M3 with the learned intent estimator, rendered with `scripts/animate.py`. The red dashed box is
the digital-twin target from the GED planner. The bottom-left text shows the active behaviour
state and the online task estimate. That estimate goes from `None` to `arch` to `horse`, because
the arch is the first half of the horse.*

![final assemblies under the three modes](docs/horse_compare.png)

## What the paper proposes, and where it is in this repo

SUBTA keeps the human in control and adds three levels of support:

| Paper | Idea | Code |
|---|---|---|
| Sec. III-A | **Task and intention estimation.** A GNN over the hands and blocks. The adjacency matrix is learned with self-attention, `A = (Attn + Attnᵀ)/2` (Eq. 1). Graph convolutions `Z = A F W` (Eq. 2). Heads: task (sigmoid) plus left/right hand action (9 classes), with a velocity branch from a 3-layer transformer. Inputs are 3 s windows at 20 Hz. | [`subta/intent/model.py`](subta/intent/model.py), [`scripts/train_intent.py`](scripts/train_intent.py) |
| Sec. III-B, Table I | **Scene graph.** Nodes are blocks (raw pose). Edges connect blocks that are in contact or at the same height. Edge attributes are `[ori w.r.t. parent, ori w.r.t. front, pos w.r.t. parent, pos w.r.t. neighbour]`, built by a rule-based heuristic `h`. | [`subta/scene_graph.py`](subta/scene_graph.py) |
| Sec. III-B, Eq. 4, Fig. 3 | **GED planner.** Graph edit distance between the current and goal graph (node, edge and attribute edits). The next goal node is chosen by BFS. Its target pose comes from the goal relative transform applied to an already-placed anchor block. One task can have several goal graphs (mirror images). | [`subta/ged.py`](subta/ged.py), [`subta/planner.py`](subta/planner.py), [`subta/tasks.py`](subta/tasks.py) |
| Sec. III-C, Table II | **Motion support.** Nine context-dependent behaviours (Approach / Snap to / Align with Object, Grasp, Align with / Unsnap / Approach / Snap to Surface, Release). A state machine runs them, with thresholds δ1, δ2, δ3 and feedback cues. | [`subta/behavior.py`](subta/behavior.py) |
| Sec. III (integration) | **Closed loop.** Online, the estimated task selects the goal graphs behind the digital-twin hint, and the estimated hand action ("Pick-up" maps to `pick`, placing actions map to `place`) gates the snapping behaviours. | [`subta/intent/online.py`](subta/intent/online.py), `run_trial(estimator=...)` |
| Sec. III-B | **Error recovery.** "Planning ... can automatically complete the task at any stage". Blocks that the GED mapping flags as misplaced (M3), or that visibly toppled (M1/M2), are picked up again and re-placed. | `run_trial(recover=True)` in [`subta/simulate.py`](subta/simulate.py) |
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

# 4) Train and evaluate the intent estimator against a naive 1-D CNN baseline (CPU, ~4 min)
python scripts/train_intent.py --subjects 12 --test-subjects 3 --trials 3 --epochs 20

# 5) Close the loop with the learned estimator (adds an "M3-learned" row to the study)
python scripts/run_study.py --participants 12 --intent checkpoints/intent_gnn.pt
python scripts/demo.py --task horse --mode M3 --intent checkpoints/intent_gnn.pt

# 6) Animated GIF of a trial
python scripts/animate.py --task horse --mode M3 --intent checkpoints/intent_gnn.pt --out docs/horse.gif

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

These come from `scripts/run_study.py --participants 12 --intent checkpoints/intent_gnn.pt`,
with error recovery on. Error means include blocks that toppled and were not repaired, so M1 and M2
have heavy tails.

| Mode | Time (s) | Success | Progress | Pos. err (m) | Ori. err (deg) | Fixes / trial |
|---|---|---|---|---|---|---|
| M1 standard teleop | 32.0 | 55.6 % | 68.8 % | 0.026 | 6.9 | 0.36 |
| M2 motion support only | 31.8 | 65.3 % | 75.5 % | 0.025 | 6.7 | 0.53 |
| M3 SUBTA (oracle task/intent) | 27.2 | 100 % | 100 % | 0.005 | 1.0 | 0.00 |
| M3 SUBTA (learned task/intent) | 30.9 | 98.6 % | 100 % | 0.006 | 1.4 | 0.07 |

The paired tests over participants give M3 vs M1 p < 0.01 for position error, orientation error
and success, and M2 vs M1 p = 0.012 for success.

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
- **Recovery:** in M1 and M2 the operator re-places blocks that visibly toppled. Each repair
  costs time, which is why M1 and M2 are slower than M3.
- **M3:** the GED planner shows the next target, which makes slips rare. Snap to Surface drives the
  block onto the planner target, which is computed from tracked poses (σ = 3 mm, 1°), so small
  errors remain.
- **M3 with learned estimates:** the hint only appears once the task estimate is confident, which
  takes at least 3 s of history, so the first block is placed M2-style. A late "Pick-up" estimate
  means snapping to the object sometimes does not fire, and the operator grasps manually. The
  operator also ignores hints that contradict their own understanding of the task (a different
  resting pose, or more than 3 cm away). As a result, a wrong task estimate costs time but rarely
  breaks the build.

## Intent estimator

`scripts/train_intent.py` generates demonstrations with the simulator and holds out whole simulated
"subjects", similar to the paper's leave-one-subject-out protocol. It reports macro F1 for the
left-hand action, right-hand action and task heads, next to the naive 1-D CNN baseline from
Table III. Labels follow the paper: Idle, Pick-up, Withdraw, Stand, Lie, Side-lie, Stand-OB,
Lie-OB, Side-lie-OB.

One run on CPU took about 4 minutes, with 4386 training windows from 9 subjects and 1592 test
windows from 3 held-out subjects:

| Model | Action (L) | Action (R) | Task |
|---|---|---|---|
| Naive 1-D CNN | 44.49 | 43.76 | 65.63 |
| Ours (attention-adjacency GNN) | **53.82** | **53.54** | **78.76** |

The graph model helps most on task recognition, which depends on the spatial relations between
blocks. Action F1 is limited because the synthetic labels change every 1–2 s and each window is
labelled by its last frame. In the closed loop, the online task estimate is correct in 68.6 % of
updates. Early updates, before the estimate is confident, count as wrong, and so do structures
that are still ambiguous, such as an arch that may become a horse.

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
  simulate.py      scripted operator, closed-loop trial, error recovery, paper metrics
  intent/          intent GNN, naive CNN baseline, synthetic dataset, online estimator
scripts/           demo.py, run_study.py, train_intent.py, animate.py
tests/             unit and integration tests
```
