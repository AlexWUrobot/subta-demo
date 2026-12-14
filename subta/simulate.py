"""Closed-loop simulation of a bimanual teleoperation trial.

A scripted "human" operator drives two virtual hands through rate commands.
Each hand has its own BehaviorController. The operator's placement intentions
are corrupted by perception noise (depth error, tilt, yaw) and, occasionally,
by a cognitive slip (e.g. putting a block in the wrong relation), which is how
standard teleoperation fails in the paper. SUBTA's digital-twin guidance (M3)
makes slips rarer and its snapping removes the residual pose noise.

Metrics follow the paper (Sec. V-A): success, completion time, progress
(correctly placed blocks / total), and position/orientation error w.r.t. the
ground truth obtained by anchoring the goal on the first placed block.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import geometry as G
from .behavior import B, BehaviorController, Mode, OperatorInput, Thresholds
from .ged import graph_edit_distance
from .planner import GEDPlanner
from .scene_graph import h
from .tasks import TASK_NAMES, TASKS, goal_graphs
from .world import World

DT = 0.05                    # 20 Hz, as in the paper's recordings
N_BLOCKS = 5                 # five identical blocks on the table
WORKSPACE = G.make_pose(np.eye(3), [0.0, 0.05, 0.0])
HOME = {
    "L": G.make_pose(np.eye(3), [-0.25, -0.10, 0.25]),
    "R": G.make_pose(np.eye(3), [0.25, -0.10, 0.25]),
}

ACTIONS = ["Idle", "Pick-up", "Withdraw", "Stand", "Lie", "Side-lie",
           "Stand-OB", "Lie-OB", "Side-lie-OB"]


@dataclass
class OperatorModel:
    pos_sigma: float = 0.010      # m, xy perception error of the intended placement
    depth_sigma: float = 0.008    # m, depth (z) error
    yaw_sigma: float = np.deg2rad(4.0)
    tilt_sigma: float = np.deg2rad(3.0)
    slip_prob: float = 0.07       # chance of a cognitive slip per block (no guidance)
    slip_prob_guided: float = 0.01
    tremor: float = 0.0008        # m per tick
    track_pos_sigma: float = 0.003            # m, block tracking noise (ArUco + RealSense)
    track_rot_sigma: float = np.deg2rad(1.0)  # rad
    gain: float = 0.25            # P-gain of the operator's reaching (per tick)
    think_time: float = 1.0       # s, pause before each block


@dataclass
class TrialResult:
    task: str
    mode: str
    success: bool
    time: float
    progress: float
    pos_err: float
    ori_err_deg: float
    ged: float
    log: List[str] = field(default_factory=list)
    frames: Optional[dict] = None
    final_blocks: Dict[int, np.ndarray] = field(default_factory=dict)  # placed blocks at the end


def _rand_rot(rng, tilt, yaw):
    return G.rotz(rng.normal(0, yaw)) @ G.rotx(rng.normal(0, tilt)) @ G.roty(rng.normal(0, tilt))


class ScriptedOperator:
    """Event-driven pick-and-place script producing rate commands for one hand."""

    def __init__(self, rng, model: OperatorModel, mode: Mode):
        self.rng, self.m, self.mode = rng, model, mode

    def reach(self, ee: np.ndarray, goal: np.ndarray, gain=None):
        g = self.m.gain if gain is None else gain
        dp = g * (goal[:3, 3] - ee[:3, 3]) + self.rng.normal(0, self.m.tremor, 3)
        dw = g * G.log_so3(goal[:3, :3] @ ee[:3, :3].T)
        return dp, dw

    @staticmethod
    def reached(ee, goal, pos=0.004, ang=np.deg2rad(2)):
        return (np.linalg.norm(ee[:3, 3] - goal[:3, 3]) < pos
                and G.rotation_angle(ee[:3, :3], goal[:3, :3]) < ang)

    def intended_placement(self, true_target: np.ndarray, guided: bool, anchor_pose):
        """The pose the human *thinks* is right: truth + slip + perception noise."""
        T = true_target.copy()
        slip = self.m.slip_prob_guided if guided else self.m.slip_prob
        slipped = self.rng.random() < slip
        if slipped:
            kind = self.rng.integers(2)
            if kind == 0:   # wrong front relation (rotated 90 deg)
                T[:3, :3] = G.rotz(np.pi / 2) @ T[:3, :3]
            else:           # wrong side (e.g. left instead of centre/right)
                axis = G.front_axis(anchor_pose[:3, :3]) if anchor_pose is not None else np.array([1., 0, 0])
                T[:3, 3] += axis * self.rng.choice([-1, 1]) * 0.04
        T[:3, :3] = _rand_rot(self.rng, self.m.tilt_sigma, self.m.yaw_sigma) @ T[:3, :3]
        T[:2, 3] += self.rng.normal(0, self.m.pos_sigma, 2)
        T[2, 3] += abs(self.rng.normal(0, self.m.depth_sigma)) * 0.5 + self.rng.normal(0, self.m.depth_sigma) * 0.5
        return T, slipped


def place_label(goal, g: int, target: np.ndarray) -> str:
    ori = G.ORI_NAMES[G.discrete_orientation(target[:3, :3])]
    return f"{ori}-OB" if goal.parents(g) else ori


def run_trial(task: str, mode: Mode | str, seed: int = 0, model: OperatorModel = OperatorModel(),
              th: Thresholds = Thresholds(), max_time: float = 240.0, record: bool = False,
              verbose: bool = False) -> TrialResult:
    mode = Mode(mode)
    rng = np.random.default_rng(seed)
    world = World(N_BLOCKS, rng)
    goals = goal_graphs(task)
    planner = GEDPlanner(goals, WORKSPACE)
    n_goal = len(TASKS[task])

    current_target = {"T": None}
    ctrls = {k: BehaviorController(world, mode, HOME[k], DT, th,
                                   target_fn=lambda: current_target["T"]) for k in HOME}
    op = ScriptedOperator(rng, model, mode)
    log: List[str] = []
    frames = {"hands": [], "blocks": [], "act_L": [], "act_R": [], "task": TASK_NAMES.index(task)}

    t = 0.0
    labels = {"L": "Idle", "R": "Idle"}

    def tick(inputs: Dict[str, OperatorInput]):
        nonlocal t
        for k, c in ctrls.items():
            c.step(inputs.get(k, OperatorInput(np.zeros(3), np.zeros(3))))
        if record:
            frames["hands"].append(np.stack([G.pose_to_vec(ctrls[k].ee) for k in ("L", "R")]))
            frames["blocks"].append(np.stack([G.pose_to_vec(world.blocks[b]) for b in sorted(world.blocks)]))
            frames["act_L"].append(ACTIONS.index(labels["L"]))
            frames["act_R"].append(ACTIONS.index(labels["R"]))
        t += DT

    def idle(seconds: float):
        for _ in range(int(seconds / DT)):
            tick({})

    def drive(k: str, goal: np.ndarray, until=None, intent=None, timeout=12.0, **btn):
        c = ctrls[k]
        for _ in range(int(timeout / DT)):
            if until is not None and until(c):
                return True
            if until is None and op.reached(c.ee, goal):
                return True
            dp, dw = op.reach(c.ee, goal)
            tick({k: OperatorInput(dp, dw, intent=intent, **btn)})
        return False

    def press(k: str, intent=None, **btn):
        tick({k: OperatorInput(np.zeros(3), np.zeros(3), intent=intent, **btn)})

    placed_count = 0
    while placed_count < n_goal and t < max_time:
        # The planner sees tracked (noisy) block poses, not the simulator truth.
        observed = {b: G.make_pose(_rand_rot(rng, model.track_rot_sigma, model.track_rot_sigma) @ T[:3, :3],
                                   T[:3, 3] + rng.normal(0, model.track_pos_sigma, 3))
                    for b, T in world.placed().items()}
        plan = planner.plan(observed)
        if plan.done or plan.next_goal_node is None:
            break
        free = world.free_blocks()
        if not free:
            break
        g = plan.next_goal_node
        goal_graph = goals[plan.goal_index]
        true_target = plan.target_pose
        anchor_pose = world.blocks[plan.anchor] if plan.anchor is not None else None
        if verbose:
            log.append(f"[t={t:6.2f}s] plan: {plan.summary()}")
        idle(model.think_time)

        # Pick the free block closest to either hand; use that hand.
        b = min(free, key=lambda x: min(np.linalg.norm(world.blocks[x][:3, 3] - ctrls[k].ee[:3, 3]) for k in HOME))
        k = "L" if world.blocks[b][0, 3] < 0 else "R"
        c = ctrls[k]
        c.log.clear()

        # ---- pick
        labels[k] = "Pick-up"
        blk = G.canonical_pose(world.blocks[b])
        grasp_goal = blk.copy()
        if mode == Mode.M1:   # the human's own grasp has a small error
            grasp_goal[:3, 3] += rng.normal(0, 0.006, 3) * np.array([1, 1, 0.5])
        above = grasp_goal.copy(); above[2, 3] += 0.08
        drive(k, above, intent="pick")
        if mode == Mode.M1:
            ok = drive(k, grasp_goal, intent="pick")
            for _ in range(3):
                press(k, grasp=True, intent="pick")
                press(k, intent="pick")
                if c.held is not None:
                    break
                drive(k, blk, intent="pick")  # retry, aiming at the block centre
        else:
            drive(k, grasp_goal, until=lambda c: c.state == B.ALIGN_W_OBJECT, intent="pick")
            press(k, grasp=True, intent="pick")
            press(k, intent="pick")
        if c.held is None:
            log.append(f"[t={t:6.2f}s] {k}: failed to grasp B{b}")
            labels[k] = "Idle"
            break
        held = c.held

        # ---- transport and place
        labels[k] = place_label(goal_graph, g, true_target)
        guided = mode == Mode.M3
        current_target["T"] = true_target if guided else None
        intended, slipped = op.intended_placement(true_target, guided, anchor_pose)
        lift = c.ee.copy(); lift[2, 3] += 0.10
        drive(k, lift, intent="place")
        ee_goal = intended @ G.inv(c.offset)
        hover = ee_goal.copy(); hover[2, 3] = max(hover[2, 3], 0) + 0.10
        drive(k, hover, intent="place")
        if mode == Mode.M1:
            drive(k, ee_goal, intent="place")
            press(k, open=True, intent="place")
            press(k, intent="place")
        else:
            reached = drive(k, ee_goal, until=lambda c: c.state == B.SNAP_TO_SURFACE and c.snap_done,
                            intent="place", timeout=8.0)
            if not reached:      # no snap triggered: lower a bit more and let go
                low = c.ee.copy(); low[2, 3] -= 0.01
                drive(k, low, intent="place", timeout=2.0)
            for _ in range(int(3.0 / DT)):
                press(k, open=True, intent="place")
                if c.held is None:
                    break
        current_target["T"] = None
        if c.held is not None:     # M2/M3 never snapped: force release
            world.release(c.held, c.obj_pose()); c.held = None; c.state = B.APPROACH_OBJECT

        if verbose:
            for line in c.log:
                log.append(f"           {k}: {line}")
            final = world.blocks[held]
            log.append(f"           {k}: placed B{held} for goal node g{g}: "
                       f"err {np.linalg.norm(final[:3, 3] - true_target[:3, 3]) * 100:.1f} cm, "
                       f"{np.rad2deg(G.symmetric_rotation_error(final[:3, :3], true_target[:3, :3])):.1f} deg"
                       + ("  (operator slip!)" if slipped else ""))

        # ---- withdraw
        labels[k] = "Withdraw"
        up = c.ee.copy(); up[2, 3] += 0.08
        drive(k, up, timeout=3.0)
        drive(k, HOME[k], timeout=4.0)
        labels[k] = "Idle"
        placed_count += 1

    res = evaluate(world, task)
    res.time, res.mode = t, mode.value
    res.log = log
    if record:
        res.frames = {k: (np.array(v) if isinstance(v, list) else v) for k, v in frames.items()}
    return res


def evaluate(world: World, task: str) -> TrialResult:
    placed = world.placed()
    cur = h(placed)
    goals = goal_graphs(task)
    results = [graph_edit_distance(cur, g) for g in goals]
    k = int(np.argmin([r.distance for r in results]))
    res, goal = results[k], goals[k]
    n_goal = len(goal.nodes)
    success = res.distance == 0 and len(cur.nodes) == n_goal

    # Anchor = first placed block; GT poses via known relative transforms.
    pos_errs, ori_errs = [], []
    correct = 0
    order = [b for b in world.placed_order if b in placed]
    anchor = next((b for b in order if res.mapping.get(b) is not None), None)
    if anchor is not None:
        ga = res.mapping[anchor]
        T_a = G.canonical_pose(placed[anchor])
        for b in order:
            gb = res.mapping.get(b)
            if gb is None:
                continue
            T_gt = T_a @ G.inv(goal.nodes[ga]["pose"]) @ goal.nodes[gb]["pose"]
            if b != anchor:
                pos_errs.append(np.linalg.norm(placed[b][:3, 3] - T_gt[:3, 3]))
                ori_errs.append(np.rad2deg(G.symmetric_rotation_error(placed[b][:3, :3], T_gt[:3, :3])))
            ok_node = cur.nodes[b]["ori"] == goal.nodes[gb]["ori"]
            ok_edges = all(goal.edges.get((res.mapping.get(x), res.mapping.get(y))) == e
                           for (x, y), e in cur.edges.items() if b in (x, y))
            correct += ok_node and ok_edges
    return TrialResult(task=task, mode="", success=success, time=0.0,
                       progress=correct / n_goal,
                       pos_err=float(np.mean(pos_errs)) if pos_errs else float("nan"),
                       ori_err_deg=float(np.mean(ori_errs)) if ori_errs else float("nan"),
                       ged=res.distance, final_blocks=placed)
