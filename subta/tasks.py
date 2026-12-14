"""Goal structures for the block-assembly tasks.

The paper uses eight tasks (Fig. 4) built from five identical wooden blocks, e.g.
"horse", "arch", "snake", "frame", "tuningfork-ly". Exact geometries are not
given, so the layouts below are reconstructions in the same spirit. Poses are
expressed in a goal frame whose origin sits on the table; the planner only uses
relative transforms between blocks, so the frame placement does not matter.

Each task lists goal poses in a natural build order (bottom-up), which the
scripted operator uses. One assembly can have several goal graphs (mirror
images); we add the mirrored layout automatically.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import geometry as G
from .scene_graph import SceneGraph, h

L, W, H = G.BLOCK_DIMS


def _rest(ori: int, yaw: float, x: float, y: float, z_bottom: float) -> np.ndarray:
    R = G.canonical_rotation(G.resting_rotation(ori, yaw))
    z = z_bottom + G.vertical_extent(R) / 2
    return G.make_pose(R, [x, y, z])


def _arch() -> List[np.ndarray]:
    return [
        _rest(G.STAND, 0, -0.045, 0, 0),
        _rest(G.STAND, 0, 0.045, 0, 0),
        _rest(G.LIE, 0, 0.0, 0, L),
    ]


def _horse() -> List[np.ndarray]:
    # Arch body + standing neck on the right end + lying head across the neck.
    return _arch() + [
        _rest(G.STAND, 0, 0.045, 0, L + H),
        _rest(G.LIE, np.pi / 2, 0.045, 0, L + H + L),
    ]


def _snake() -> List[np.ndarray]:
    return [_rest(G.LIE, np.pi / 2, x, 0, 0) for x in (0.0, 0.07, 0.14, 0.21)]


def _frame() -> List[np.ndarray]:
    return [
        _rest(G.LIE, np.pi / 2, -0.045, 0, 0),
        _rest(G.LIE, np.pi / 2, 0.045, 0, 0),
        _rest(G.LIE, 0, 0.0, -0.035, H),
        _rest(G.LIE, 0, 0.0, 0.035, H),
    ]


def _tuningfork() -> List[np.ndarray]:
    return [
        _rest(G.LIE, 0, 0.0, 0, 0),
        _rest(G.STAND, 0, -0.04, 0, H),
        _rest(G.STAND, 0, 0.04, 0, H),
    ]


def _tower() -> List[np.ndarray]:
    return [
        _rest(G.SIDE_LIE, 0, 0.0, 0, 0),
        _rest(G.LIE, np.pi / 2, 0.0, 0, W),
        _rest(G.SIDE_LIE, 0, 0.0, 0, W + H),
    ]


TASKS: Dict[str, List[np.ndarray]] = {
    "arch": _arch(),
    "horse": _horse(),
    "snake": _snake(),
    "frame": _frame(),
    "tuningfork": _tuningfork(),
    "tower": _tower(),
}
TASK_NAMES = list(TASKS)


def _mirror(poses: List[np.ndarray]) -> List[np.ndarray]:
    M = np.diag([-1.0, 1.0, 1.0])
    out = []
    for T in poses:
        R = M @ T[:3, :3] @ M  # reflect about the x = 0 plane, keep det = +1
        p = M @ T[:3, 3]
        out.append(G.make_pose(G.canonical_rotation(R), p))
    return out


def goal_graphs(task: str) -> List[SceneGraph]:
    """All acceptable goal graphs for a task (original + mirror if different)."""
    poses = TASKS[task]
    graphs = [h({i + 1: T for i, T in enumerate(poses)})]
    mirrored = h({i + 1: T for i, T in enumerate(_mirror(poses))})
    from .ged import graph_edit_distance
    if graph_edit_distance(mirrored, graphs[0]).distance > 0:
        graphs.append(mirrored)
    return graphs
