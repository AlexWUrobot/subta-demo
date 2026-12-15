#!/usr/bin/env python3
"""Render a trial as an animated GIF: blocks, both hands, the digital-twin
target (red wireframe), the active behaviour state, and the task estimate.

    python scripts/animate.py --task horse --mode M3 --out docs/horse_m3.gif
    python scripts/animate.py --task horse --mode M3 --intent checkpoints/intent_gnn.pt
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

from subta import geometry as G  # noqa: E402
from subta.simulate import run_trial  # noqa: E402
from subta.tasks import TASK_NAMES  # noqa: E402

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def box(T):
    hx, hy, hz = G.BLOCK_DIMS / 2
    c = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = (T[:3, :3] @ c.T).T + T[:3, 3]
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    edges = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [[w[i] for i in f] for f in faces], [[w[a], w[b]] for a, b in edges]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="horse", choices=TASK_NAMES)
    ap.add_argument("--mode", default="M3", choices=["M1", "M2", "M3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--intent", default=None, help="intent GNN checkpoint (learned task/intent)")
    ap.add_argument("--step", type=int, default=4, help="simulation ticks per GIF frame")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", default="docs/trial.gif")
    a = ap.parse_args()

    est = None
    if a.intent:
        from subta.intent.online import IntentEstimator
        est = IntentEstimator(a.intent)
    res = run_trial(a.task, a.mode, seed=a.seed, record=True, estimator=est)
    f = res.frames
    idx = list(range(0, len(f["hands"]), a.step)) + [len(f["hands"]) - 1] * a.fps  # hold last frame

    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_subplot(projection="3d")

    def draw(i):
        ax.cla()
        ax.set_xlim(-0.40, 0.40); ax.set_ylim(-0.45, 0.20); ax.set_zlim(0, 0.32)
        ax.set_box_aspect((0.8, 0.65, 0.32))
        ax.view_init(elev=24, azim=-62)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for j, v in enumerate(f["blocks"][i]):
            faces, _ = box(G.vec_to_pose(v))
            ax.add_collection3d(Poly3DCollection(faces, facecolor=COLORS[j % 5], edgecolor="k",
                                                 linewidth=0.4, alpha=0.95))
        tgt = f["target"][i]
        if not np.isnan(tgt[0]):
            _, edges = box(G.vec_to_pose(tgt))
            ax.add_collection3d(Line3DCollection(edges, colors="red", linewidths=1.6, linestyles="--"))
        for k, (col, name) in enumerate((("#1f77b4", "L"), ("#ff7f0e", "R"))):
            p = f["hands"][i][k][:3]
            ax.scatter([p[0]], [p[1]], [p[2]], color=col, s=40, depthshade=False)
            ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], color=col, lw=0.6, alpha=0.5)
        active = "L" if f["state_L"][i] != "1 Approach Object" or f["held"][i][0] else "R"
        state = f[f"state_{active}"][i]
        est_t = f["est_task"][i]
        t = i * 0.05
        ax.set_title(f"{a.mode} | task '{a.task}' | t = {t:5.1f} s", fontsize=10)
        fig.texts.clear()
        fig.text(0.02, 0.04, f"hand {active}: {state}", fontsize=9, family="monospace")
        fig.text(0.02, 0.0, f"task estimate: {est_t}", fontsize=9, family="monospace")
        fig.text(0.62, 0.04, "- - digital-twin target", fontsize=8, color="red")

    anim = FuncAnimation(fig, lambda n: draw(idx[n]), frames=len(idx), interval=1000 / a.fps)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    anim.save(a.out, writer=PillowWriter(fps=a.fps))
    print(f"saved {a.out} ({len(idx)} frames, {os.path.getsize(a.out) / 1e6:.1f} MB); "
          f"trial success={res.success}, time={res.time:.1f}s")


if __name__ == "__main__":
    main()
