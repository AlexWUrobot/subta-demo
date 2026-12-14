"""Exact graph edit distance for small labelled scene graphs (paper Eq. 4).

    d_GED(G_t, G_T) = min_{pi in P(G_t, G_T)} sum_{o in pi} c(o)

Edit operations (unit cost each, c(o) >= 0):
  o1  add / delete / modify a node (modify = change its resting orientation)
  o2  add / delete an edge
  o3  modify an edge attribute vector

With at most five blocks we can enumerate every node correspondence exactly
(each current node maps to a distinct goal node or is deleted), which avoids a
networkx dependency and returns the optimal mapping the planner needs.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Optional

from .scene_graph import SceneGraph

C_NODE = 1.0
C_EDGE = 1.0
C_ATTR = 1.0


@dataclass
class GEDResult:
    distance: float
    mapping: Dict[int, Optional[int]]   # current node -> goal node (None = delete)

    def inverse(self) -> Dict[int, int]:
        return {g: c for c, g in self.mapping.items() if g is not None}


def _cost(cur: SceneGraph, goal: SceneGraph, m: Dict[int, Optional[int]]) -> float:
    cost = 0.0
    mapped_goal = {g for g in m.values() if g is not None}
    for c, g in m.items():
        if g is None:
            cost += C_NODE                        # delete node
        elif cur.nodes[c]["ori"] != goal.nodes[g]["ori"]:
            cost += C_NODE                        # modify node label
    cost += C_NODE * (len(goal.nodes) - len(mapped_goal))   # insert nodes

    inv = {g: c for c, g in m.items() if g is not None}
    # Edges of the current graph.
    for (a, b), attr in cur.edges.items():
        ga, gb = m[a], m[b]
        if ga is None or gb is None or (ga, gb) not in goal.edges:
            cost += C_EDGE
        elif goal.edges[(ga, gb)] != attr:
            cost += C_ATTR
    # Goal edges with no counterpart.
    for (ga, gb) in goal.edges:
        a, b = inv.get(ga), inv.get(gb)
        if a is None or b is None or (a, b) not in cur.edges:
            cost += C_EDGE
    return cost


def graph_edit_distance(cur: SceneGraph, goal: SceneGraph) -> GEDResult:
    cur_ids = sorted(cur.nodes)
    goal_ids = sorted(goal.nodes)
    best = GEDResult(float("inf"), {})
    targets = goal_ids + [None] * len(cur_ids)
    seen = set()
    for perm in itertools.permutations(targets, len(cur_ids)):
        if perm in seen:
            continue
        seen.add(perm)
        m = dict(zip(cur_ids, perm))
        c = _cost(cur, goal, m)
        if c < best.distance:
            best = GEDResult(c, m)
            if c == 0:
                break
    if not cur_ids:
        best = GEDResult(_cost(cur, goal, {}), {})
    return best
