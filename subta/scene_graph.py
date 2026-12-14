"""Scene-graph representation of a block assembly (paper Sec. III-B, Table I).

Nodes are blocks; each carries its raw SE(3) pose and its discrete resting
orientation. Edges are created only between blocks that are in contact
(parent -> child, child resting on parent) or at the same height (neighbours).

Edge attributes follow Table I:

    [ori_wrt_parent, ori_wrt_front, pos_wrt_parent, pos_wrt_neighbor]

    ori_wrt_parent : 0 -, 1 Stand, 2 Lie, 3 Side-lie
    ori_wrt_front  : 0 -, 1 Parallel, 2 Perpendicular
    pos_wrt_parent : 0 -, 1 Center, 2 Left, 3 Right
    pos_wrt_neighbor: 0 -, 1 Left, 2 Right

Example from the paper: B5 lying centrally on top of B4, perpendicular to its
front face -> [2, 2, 1, 0].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from . import geometry as G

PARALLEL, PERPENDICULAR = 1, 2
CENTER, LEFT, RIGHT = 1, 2, 3
N_LEFT, N_RIGHT = 1, 2

FRONT_NAMES = {0: "-", PARALLEL: "Parallel", PERPENDICULAR: "Perpendicular"}
POS_NAMES = {0: "-", CENTER: "Center", LEFT: "Left", RIGHT: "Right"}
NEIGH_NAMES = {0: "-", N_LEFT: "Left", N_RIGHT: "Right"}

# Heuristic thresholds of the rule-based function h.
CONTACT_TOL = 0.012       # m, vertical gap tolerated for "resting on" (half a block thickness)
SAME_HEIGHT_TOL = 0.012   # m, bottom-height difference for "same height"
NEIGHBOR_RADIUS = 0.20    # m, max centre distance for a neighbour edge
CENTER_TOL = 0.015        # m, offset along parent front axis counted as centre


Edge = Tuple[int, int]


@dataclass
class SceneGraph:
    nodes: Dict[int, dict] = field(default_factory=dict)   # id -> {"pose", "ori"}
    edges: Dict[Edge, Tuple[int, int, int, int]] = field(default_factory=dict)

    def parents(self, n: int):
        return [a for (a, b), e in self.edges.items() if b == n and e[3] == 0]

    def children(self, n: int):
        return [b for (a, b), e in self.edges.items() if a == n and e[3] == 0]

    def neighbors(self, n: int):
        return [b for (a, b), e in self.edges.items() if a == n and e[3] != 0]

    def base_nodes(self):
        return [n for n in self.nodes if not self.parents(n)]

    def describe(self) -> str:
        lines = []
        for n, d in sorted(self.nodes.items()):
            lines.append(f"  B{n}: {G.ORI_NAMES[d['ori']]}")
        for (a, b), e in sorted(self.edges.items()):
            if e[3] == 0:
                lines.append(
                    f"  B{a} -> B{b}: {list(e)}  ({G.ORI_NAMES[e[0]]}, "
                    f"{FRONT_NAMES[e[1]]}, {POS_NAMES[e[2]]} on parent)"
                )
            else:
                lines.append(f"  B{a} ~ B{b}: {list(e)}  (B{b} is {NEIGH_NAMES[e[3]]} neighbour)")
        return "\n".join(lines)


def _bottom(T: np.ndarray) -> float:
    return T[2, 3] - G.vertical_extent(T[:3, :3]) / 2


def _top(T: np.ndarray) -> float:
    return T[2, 3] + G.vertical_extent(T[:3, :3]) / 2


def rests_on(child: np.ndarray, parent: np.ndarray) -> bool:
    if abs(_bottom(child) - _top(parent)) > CONTACT_TOL:
        return False
    return G.quads_overlap(G.footprint_corners(child), G.footprint_corners(parent))


def parent_edge_attr(child: np.ndarray, parent: np.ndarray) -> Tuple[int, int, int, int]:
    ori = G.discrete_orientation(child[:3, :3])
    fa_p = G.front_axis(parent[:3, :3])
    fa_c = G.front_axis(child[:3, :3])
    front = PARALLEL if abs(fa_p @ fa_c) > np.cos(np.pi / 4) else PERPENDICULAR
    off = (child[:3, 3] - parent[:3, 3])[:2] @ fa_p[:2]
    if abs(off) <= CENTER_TOL:
        pos = CENTER
    else:
        pos = RIGHT if off > 0 else LEFT
    return (ori, front, pos, 0)


def h(poses: Dict[int, np.ndarray]) -> SceneGraph:
    """Rule-based heuristic that builds the scene graph from block poses."""
    g = SceneGraph()
    for i, T in poses.items():
        g.nodes[i] = {"pose": T, "ori": G.discrete_orientation(T[:3, :3])}
    ids = sorted(poses)
    for i in ids:
        for j in ids:
            if i == j:
                continue
            if rests_on(poses[j], poses[i]):
                g.edges[(i, j)] = parent_edge_attr(poses[j], poses[i])
    for a_idx, i in enumerate(ids):
        for j in ids[a_idx + 1:]:
            Ti, Tj = poses[i], poses[j]
            if abs(_bottom(Ti) - _bottom(Tj)) > SAME_HEIGHT_TOL:
                continue
            if (i, j) in g.edges or (j, i) in g.edges:
                continue
            d = Tj[:3, 3] - Ti[:3, 3]
            if np.linalg.norm(d[:2]) > NEIGHBOR_RADIUS:
                continue
            # Left/right in the viewer frame (viewer looks along +y, so +x is
            # right). For blocks one behind the other, "right" means farther (+y).
            j_right = d[0] > 0 if abs(d[0]) >= abs(d[1]) else d[1] > 0
            g.edges[(i, j)] = (0, 0, 0, N_RIGHT if j_right else N_LEFT)
            g.edges[(j, i)] = (0, 0, 0, N_LEFT if j_right else N_RIGHT)
    return g


def supported(child: np.ndarray, supports) -> bool:
    """Crude static-stability check: centre of mass inside the support polygon
    (convex hull of all supporting footprints)."""
    if not supports:
        return False
    pts = np.concatenate([G.footprint_corners(T) for T in supports])
    return G.point_in_quad(child[:2, 3], G.convex_hull(pts))
