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

---

# 中文說明

這是 ICRA 2026 論文 **SUBTA**（Honda Research Institute）的非官方示範實作，僅供學習，並非作者的程式碼。
原系統使用雙臂機器人、VR（HTC Vive Pro Eye）與 ArUco 追蹤；本 repo 改用輕量的桌面運動學模擬器與
腳本化的「人類操作者」，讓每個模組的運作方式與彼此的互動都能直接執行與觀察。

## 論文要解決的問題

雙臂遙操作（bimanual teleoperation）在做結構化組裝（例如用積木搭出指定形狀）時很困難：
操作者透過 VR 看不準深度、手會抖、放下時容易歪斜或偏移，而且要一邊記住目標結構一邊操作，
認知負擔很高。常見的兩種解法各有缺點：

- **完全自主**：人沒有主導權，遇到任務改變或錯誤時難以介入。
- **純遙操作**：人完全主導，但精度與效率都差。

SUBTA 的核心想法是 **「人保持主導，系統依據理解到的任務與意圖提供分層輔助」**（user-guided, supported）。

## 論文的主要貢獻

1. **任務與意圖估計（Sec. III-A）**
   - 把雙手與所有積木視為圖的節點，用 **self-attention 學出鄰接矩陣** `A = (Attn + Attnᵀ)/2`，
     再做圖卷積 `Z = A F W`。不需要人工定義哪些物體彼此相關。
   - 加入時間位置編碼（tAPE）與速度的 Transformer 分支，輸入 3 秒、20 Hz 的時間窗。
   - 同時輸出 **任務類別**（要搭哪個結構）以及 **左右手各自的動作**（Idle、Pick-up、Withdraw、Stand、Lie、
     Side-lie，以及放在其他積木上的版本，共 9 類）。
   - 論文中此模型在 F1 上明顯優於單純的 1-D CNN 基線。

2. **場景圖與圖編輯距離（GED）規劃器（Sec. III-B）**
   - 用規則式啟發函數 `h` 把當前積木狀態轉成 **場景圖**：節點是積木，接觸或同高度的積木之間有邊，
     邊屬性是 Table I 的 `[相對父節點方向, 相對正面方向, 相對父節點位置, 相對鄰居位置]`。
   - 把當前圖與目標圖比較 **圖編輯距離**，得到哪些積木已經放對、哪些放錯，再用 BFS 選出下一個要放的節點。
   - 目標位姿是由「已放好的錨點積木」加上目標圖中的相對轉換算出來的，所以 **不需要絕對座標**，
     結構可以在桌上任何位置、任何朝向搭建；也支援鏡像等多個等價目標。
   - 因為每一步都是重新比較當前狀態與目標，**任何階段都能接手並完成任務**，也能發現並修正錯誤。
   - 結果以數位分身（digital twin）提示的形式顯示給操作者。

3. **情境相依的運動輔助（Sec. III-C, Table II）**
   - 把一次「拿起並放下」拆成 9 個行為：接近物體、吸附到物體、與物體對齊、抓取、
     與平面對齊、脫離平面、接近平面、吸附到平面、釋放。
   - 每個行為定義了 **觸發條件**（距離門檻 δ1、δ2、δ3、按鈕、手指張開）、**使用者保有哪些自由度**、
     以及 **系統自主做什麼**，並搭配視覺與觸覺回饋。
   - 結合規劃器後，「吸附到平面」會直接把積木帶到規劃器算出的目標位姿。

4. **整合與使用者研究（Sec. IV）**
   - 估計出的任務決定使用哪個目標圖，估計出的手部動作決定何時啟動吸附，三個模組形成閉環。
   - 受試者內實驗比較三種模式：M1 一般遙操作、M2 只有運動輔助、M3 完整 SUBTA。
     論文 Table V：成功率 55.6 / 69.7 / 75.0 %，位置誤差 0.033 / 0.021 / 0.016 m，
     M3 在精度、成功率與主觀負擔上都最好。

**為什麼有價值**：它不是單一演算法的改進，而是一個完整的 **共享控制（shared autonomy）框架**，
把「學習式意圖理解」、「可解釋的圖式規劃」和「分層運動輔助」接在一起，
並用真實的使用者研究證明，在人保持主導的前提下仍能大幅提升組裝的精度與成功率。

## 本 repo 對應的實作

| 論文 | 內容 | 程式碼 |
|---|---|---|
| III-A | 注意力鄰接 GNN 意圖估計器、1-D CNN 基線 | `subta/intent/model.py`、`scripts/train_intent.py` |
| III-B, Table I | 場景圖與啟發函數 `h` | `subta/scene_graph.py` |
| III-B, Eq. 4 | 精確 GED、BFS 選下一個節點、錨點目標位姿、鏡像目標 | `subta/ged.py`、`subta/planner.py`、`subta/tasks.py` |
| III-C, Table II | 9 狀態行為狀態機、門檻與回饋 | `subta/behavior.py` |
| III 整合 | 線上任務／意圖估計接進控制迴路 | `subta/intent/online.py`、`run_trial(estimator=...)` |
| III-B | 錯誤修復：重新放置放錯或倒下的積木 | `run_trial(recover=True)` |
| IV, Table V | M1 / M2 / M3 模擬使用者研究與指標 | `subta/simulate.py`、`scripts/run_study.py` |

## 快速開始

```bash
pip install numpy matplotlib          # 基本示範
pip install torch scipy pytest        # 選用：意圖模型、p 值、測試

python scripts/demo.py --task horse --mode M3                     # 看一次 SUBTA 試驗
python scripts/demo.py --task horse --compare --seed 3 --plot docs/horse_compare.png
python scripts/run_study.py --participants 12                     # 模擬使用者研究（約 10 秒）
python scripts/train_intent.py --subjects 12 --test-subjects 3 --trials 3 --epochs 20   # CPU 約 4 分鐘
python scripts/run_study.py --participants 12 --intent checkpoints/intent_gnn.pt         # 加入「M3-learned」
python scripts/animate.py --task horse --mode M3 --intent checkpoints/intent_gnn.pt --out docs/horse.gif
python -m pytest -q tests
```

模型檔 `checkpoints/intent_gnn.pt` 沒有放進 repo，使用 `--intent` 前請先執行 `train_intent.py`。

## 模擬結果摘要

12 位模擬受試者、6 個任務、開啟錯誤修復：

| 模式 | 時間 (s) | 成功率 | 位置誤差 (m) | 方向誤差 (deg) |
|---|---|---|---|---|
| M1 一般遙操作 | 32.0 | 55.6 % | 0.026 | 6.9 |
| M2 只有運動輔助 | 31.8 | 65.3 % | 0.025 | 6.7 |
| M3 SUBTA（真值任務／意圖） | 27.2 | 100 % | 0.005 | 1.0 |
| M3 SUBTA（學習到的任務／意圖） | 30.9 | 98.6 % | 0.006 | 1.4 |

意圖估計（未見過的受試者，macro F1 %）：

| 模型 | 左手動作 | 右手動作 | 任務 |
|---|---|---|---|
| 1-D CNN 基線 | 44.49 | 43.76 | 65.63 |
| 注意力鄰接 GNN | **53.82** | **53.54** | **78.76** |

模擬器只重現論文的 **趨勢**，不是實際數字。M3 在這裡達到 100 % 是因為模擬操作者一定會採用正確的提示；
學習版的任務估計會從 `None` → `arch` → `horse`，因為 arch 正好是 horse 的前半段，對應論文提到的任務重疊。

## 簡化之處

- 論文沒有給積木尺寸，這裡用 12 × 4 × 2.4 cm。
- 任務形狀（arch、horse、snake、frame、tuningfork、tower）是參考論文圖 2、圖 4 重建的，不是原始配置。
- 接觸容差、中心容差等門檻是自行選定的。
- GED 以列舉節點對應精確計算，適用於 5 塊以內，編輯成本皆為 1。
- 沒有機械手臂，末端執行器是自由的 SE(3) 座標系，物理只有「沉降與傾倒」規則。
- 意圖網路依論文描述實作，論文未提及的超參數為推測值。
