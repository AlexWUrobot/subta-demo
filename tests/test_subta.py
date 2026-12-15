import numpy as np
import pytest

from subta import geometry as G
from subta.behavior import B, Mode
from subta.ged import graph_edit_distance
from subta.planner import GEDPlanner
from subta.scene_graph import CENTER, PERPENDICULAR, h
from subta.simulate import WORKSPACE, run_trial
from subta.tasks import TASK_NAMES, TASKS, goal_graphs


def test_paper_edge_example():
    """B5 lying centrally on top of B4, perpendicular to its front -> [2, 2, 1, 0]."""
    b4 = TASKS["horse"][3]
    b5 = TASKS["horse"][4]
    rot = G.make_pose(G.rotz(np.pi / 2) @ b5[:3, :3], b5[:3, 3])  # turn B5 by 90 deg
    g = h({4: b4, 5: rot})
    lie_on_stand = g.edges[(4, 5)]
    assert lie_on_stand[2] == CENTER
    g2 = h({1: TASKS["arch"][0], 3: TASKS["arch"][2]})
    assert g2.edges[(1, 3)] == (G.LIE, PERPENDICULAR, CENTER, 0)


@pytest.mark.parametrize("task", TASK_NAMES)
def test_goal_graph_self_distance_zero(task):
    g = goal_graphs(task)[0]
    assert graph_edit_distance(g, g).distance == 0


def test_ged_counts_missing_node_and_edges():
    goal = goal_graphs("arch")[0]
    partial = h({k: goal.nodes[k]["pose"] for k in (1, 2)})
    # Missing top block: 1 node + 2 parent edges.
    assert graph_edit_distance(partial, goal).distance == 3


def test_scene_graph_robust_to_tracking_noise():
    rng = np.random.default_rng(0)
    for task in TASK_NAMES:
        goal = goal_graphs(task)[0]
        for _ in range(20):
            noisy = {k: G.make_pose(G.rotz(rng.normal(0, 0.02)) @ d["pose"][:3, :3],
                                    d["pose"][:3, 3] + rng.normal(0, 0.002, 3))
                     for k, d in goal.nodes.items()}
            assert graph_edit_distance(h(noisy), goal).distance == 0, task


def test_planner_completes_task_from_scratch():
    for task in TASK_NAMES:
        planner = GEDPlanner(goal_graphs(task), WORKSPACE)
        placed = {}
        for i in range(len(TASKS[task])):
            plan = planner.plan(placed)
            assert plan.target_pose is not None
            placed[100 + i] = plan.target_pose
        assert planner.plan(placed).done, task


def test_canonical_rotation_stable_under_noise():
    rng = np.random.default_rng(1)
    for ori in (G.STAND, G.LIE, G.SIDE_LIE):
        for yaw in (0, np.pi / 2, 0.3, -1.2):  # (45 deg is the inherent x/y tie)
            R0 = G.canonical_rotation(G.resting_rotation(ori, yaw))
            for _ in range(20):
                Rn = G.exp_so3(rng.normal(0, 0.02, 3)) @ R0
                assert G.rotation_angle(G.canonical_rotation(Rn), R0) < 0.1


def test_m3_trial_runs_full_behavior_sequence():
    r = run_trial("arch", Mode.M3, seed=1, verbose=True)
    text = "\n".join(r.log)
    for b in B:
        assert b.value in text
    assert r.success


def test_supported_modes_beat_baseline_on_accuracy():
    errs = {m: [] for m in ("M1", "M3")}
    for m in errs:
        for s in range(5):
            r = run_trial("tower", m, seed=s)
            errs[m].append(r.pos_err)
    assert np.nanmean(errs["M3"]) < np.nanmean(errs["M1"])


def test_recovery_repairs_toppled_blocks():
    """Re-picking toppled blocks happens and improves average progress in M2."""
    on = [run_trial("arch", "M2", seed=s, recover=True) for s in range(12)]
    off = [run_trial("arch", "M2", seed=s, recover=False) for s in range(12)]
    assert sum(r.fixes for r in on) > 0
    assert np.mean([r.progress for r in on]) > np.mean([r.progress for r in off])


def test_held_block_moves_with_hand_in_recording():
    r = run_trial("arch", "M3", seed=0, record=True)
    blocks = r.frames["blocks"]          # (T, 5, 7)
    held = r.frames["held"]              # (T, 2)
    t = next(i for i in range(len(held)) if held[i][1] or held[i][0])
    b = (held[t][0] or held[t][1]) - 1
    moved = np.linalg.norm(blocks[t + 40, b, :3] - blocks[t, b, :3])
    assert moved > 0.03


def test_online_estimator_runs_in_loop(tmp_path):
    torch = pytest.importorskip("torch")
    from subta.intent.model import IntentGNN
    from subta.intent.online import IntentEstimator
    from subta.simulate import ACTIONS
    m = IntentGNN(n_tasks=len(TASK_NAMES))
    ck = tmp_path / "ck.pt"
    torch.save({"state_dict": m.state_dict(), "mu": np.zeros((1, 1, 1, 7)), "sd": np.ones((1, 1, 1, 7)),
                "tasks": TASK_NAMES, "actions": ACTIONS}, ck)
    est = IntentEstimator(str(ck), conf=0.0)
    r = run_trial("arch", "M3", seed=0, estimator=est)
    assert len(est.history) > 0 and est.task in TASK_NAMES
    assert r.time > 0
