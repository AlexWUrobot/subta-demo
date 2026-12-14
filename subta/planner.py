"""GED-based task planner (paper Sec. III-B, Fig. 3).

At every step:
  1. Build the current scene graph G_t from the placed blocks (heuristic h).
  2. Compare it with every goal graph G_T of the estimated task; keep the one
     with the smallest graph edit distance.
  3. From the optimal node mapping, pick the next goal node to realise. Its
     parents (and, for ground blocks, its neighbours) must already be placed.
     Candidates are visited in BFS order from the base of the goal graph.
  4. Find an anchor (placed parent, else neighbour, else any placed block) and
     compute the target pose by applying the known goal-frame relative
     transform to the anchor's actual pose. This is the pose rendered in the
     digital twin for the operator.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import geometry as G
from .ged import GEDResult, graph_edit_distance
from .scene_graph import SceneGraph, h


@dataclass
class Plan:
    goal_index: int
    ged: float
    mapping: Dict[int, Optional[int]]
    next_goal_node: Optional[int] = None
    target_pose: Optional[np.ndarray] = None
    anchor: Optional[int] = None
    misplaced: List[int] = field(default_factory=list)  # current blocks to fix
    done: bool = False

    def summary(self) -> str:
        if self.done:
            return f"GED=0 -> assembly complete"
        s = f"GED={self.ged:.0f}"
        if self.next_goal_node is not None:
            p = self.target_pose[:3, 3]
            anc = f"B{self.anchor}" if self.anchor is not None else "workspace"
            s += (f", next goal node g{self.next_goal_node} at "
                  f"({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) "
                  f"[{G.ORI_NAMES[G.discrete_orientation(self.target_pose[:3, :3])]}, "
                  f"anchor {anc}]")
        if self.misplaced:
            s += f", fix: {['B%d' % b for b in self.misplaced]}"
        return s


def _bfs_order(goal: SceneGraph) -> List[int]:
    order, seen = [], set()
    q = deque(sorted(goal.base_nodes()))
    while q:
        n = q.popleft()
        if n in seen:
            continue
        seen.add(n)
        order.append(n)
        for m in sorted(goal.neighbors(n)) + sorted(goal.children(n)):
            if m not in seen:
                q.append(m)
    return order


class GEDPlanner:
    def __init__(self, goals: List[SceneGraph], workspace: np.ndarray):
        self.goals = goals
        self.workspace = workspace   # where the goal frame lands if nothing is placed

    def set_goals(self, goals: List[SceneGraph]):
        self.goals = goals

    def plan(self, placed: Dict[int, np.ndarray]) -> Plan:
        cur = h(placed)
        results = [graph_edit_distance(cur, g) for g in self.goals]
        k = int(np.argmin([r.distance for r in results]))
        res, goal = results[k], self.goals[k]
        plan = Plan(goal_index=k, ged=res.distance, mapping=res.mapping)
        if res.distance == 0 and len(cur.nodes) == len(goal.nodes):
            plan.done = True
            return plan

        inv = res.inverse()
        plan.misplaced = self._misplaced(cur, goal, res)

        for g in _bfs_order(goal):
            if g in inv:
                continue
            parents = goal.parents(g)
            if parents and not all(p in inv for p in parents):
                continue
            # Anchor: a correctly placed parent, else neighbour, else any correct
            # block; blocks flagged as misplaced are only used as a last resort.
            good = [x for x in inv if inv[x] not in plan.misplaced]
            anchor_g = None
            for pool in (good, list(inv)):
                for cand in parents + goal.neighbors(g) + sorted(pool):
                    if cand in pool:
                        anchor_g = cand
                        break
                if anchor_g is not None:
                    break
            plan.next_goal_node = g
            T_goal_g = goal.nodes[g]["pose"]
            if anchor_g is None:
                plan.target_pose = self.workspace @ T_goal_g
            else:
                a = inv[anchor_g]
                plan.anchor = a
                T_a = G.canonical_pose(cur.nodes[a]["pose"])
                T = T_a @ G.inv(goal.nodes[anchor_g]["pose"]) @ T_goal_g
                plan.target_pose = G.make_pose(G.settle_rotation(T[:3, :3]), T[:3, 3])
            break
        return plan

    @staticmethod
    def _misplaced(cur: SceneGraph, goal: SceneGraph, res: GEDResult) -> List[int]:
        bad = set()
        for c, g in res.mapping.items():
            if g is None or cur.nodes[c]["ori"] != goal.nodes[g]["ori"]:
                bad.add(c)
        for (a, b), attr in cur.edges.items():
            ga, gb = res.mapping.get(a), res.mapping.get(b)
            if ga is None or gb is None:
                continue
            if goal.edges.get((ga, gb)) != attr:
                bad.add(b)
        return sorted(bad)
