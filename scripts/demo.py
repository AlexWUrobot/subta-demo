#!/usr/bin/env python3
"""Run one teleoperation trial and show what SUBTA does at every step.

    python scripts/demo.py --task horse --mode M3 --seed 0
    python scripts/demo.py --task arch --compare --plot docs/arch.png

Prints the planner output (graph edit distance, next goal node, target pose),
the behaviour-controller transitions (Table II) with their feedback cues, and
the final scene graph and metrics. With --compare, runs M1/M2/M3 on the same
scene and plots the final structures side by side.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from subta import geometry as G  # noqa: E402
from subta.scene_graph import h  # noqa: E402
from subta.simulate import run_trial  # noqa: E402
from subta.tasks import TASK_NAMES, goal_graphs  # noqa: E402


def box_faces(T):
    hx, hy, hz = G.BLOCK_DIMS / 2
    c = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = (T[:3, :3] @ c.T).T + T[:3, 3]
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[w[i] for i in f] for f in idx]


def plot_compare(task, seed, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(5 * len(results), 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    for k, (mode, res, blocks) in enumerate(results):
        ax = fig.add_subplot(1, len(results), k + 1, projection="3d")
        for i, (b, T) in enumerate(sorted(blocks.items())):
            ax.add_collection3d(Poly3DCollection(box_faces(T), facecolor=colors[i % 5],
                                                 edgecolor="k", linewidth=0.5, alpha=0.9))
        pts = np.array([T[:3, 3] for T in blocks.values()])
        ctr = pts.mean(0)
        r = 0.14
        ax.set_xlim(ctr[0] - r, ctr[0] + r)
        ax.set_ylim(ctr[1] - r, ctr[1] + r)
        ax.set_zlim(0, 2 * r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=-70)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ok = "success" if res.success else f"failed (GED {res.ged:.0f})"
        ax.set_title(f"{mode}: {ok}\npos err {res.pos_err * 100:.1f} cm, ori err {res.ori_err_deg:.1f} deg",
                     fontsize=10)
    fig.suptitle(f"Task '{task}' (seed {seed}): final assemblies", fontsize=12)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="horse", choices=TASK_NAMES)
    ap.add_argument("--mode", default="M3", choices=["M1", "M2", "M3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", action="store_true", help="run M1, M2, M3 on the same scene")
    ap.add_argument("--plot", default=None, help="save a PNG of the final structures")
    ap.add_argument("--intent", default=None, help="intent GNN checkpoint: use learned task/intent estimates")
    ap.add_argument("--no-recover", action="store_true", help="disable error recovery")
    a = ap.parse_args()
    est = None
    if a.intent:
        from subta.intent.online import IntentEstimator
        est = IntentEstimator(a.intent)

    print(f"Goal scene graph for '{a.task}' (Table I edge attributes):")
    print(goal_graphs(a.task)[0].describe())

    modes = ["M1", "M2", "M3"] if a.compare else [a.mode]
    results = []
    for m in modes:
        res = run_trial(a.task, m, seed=a.seed, verbose=True, recover=not a.no_recover,
                        estimator=est if m == "M3" else None)
        print(f"\n{'=' * 30} {m} {'=' * 30}")
        if not a.compare or m == "M3":
            print("\n".join(res.log))
        print(f"\nFinal scene graph ({m}):")
        print(h(res.final_blocks).describe())
        print(f"\n{m}: success={res.success}  time={res.time:.1f}s  progress={res.progress:.0%}  "
              f"pos_err={res.pos_err * 100:.2f}cm  ori_err={res.ori_err_deg:.2f}deg  GED={res.ged:.0f}  "
              f"fixes={res.fixes}")
        if est is not None and m == "M3":
            print("online task estimate (every 0.25 s, sampled every 2.5 s):",
                  " ".join(str(x[1]) for x in est.history[::10]))
        results.append((m, res, res.final_blocks))

    if a.plot:
        plot_compare(a.task, a.seed, results, a.plot)


if __name__ == "__main__":
    main()
