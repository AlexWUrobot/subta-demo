"""Minimal kinematic tabletop world with a crude "gravity settle" on release."""
from __future__ import annotations

from typing import Dict, Optional, Set

import numpy as np

from . import geometry as G
from .scene_graph import supported

SLIDE_PER_DROP = 0.3    # m of xy slide (std) per m of drop height
SLIDE_PER_TILT = 0.05   # m of xy slide (std) per rad of tilt at release
YAW_PER_SLIDE = 8.0     # rad of yaw jitter per m of slide

# Blocks cannot interpenetrate: a released block lands on the highest block whose
# footprint overlaps its own (even if it was released slightly "inside" it).


class World:
    def __init__(self, n_blocks: int, rng: np.random.Generator):
        self.blocks: Dict[int, np.ndarray] = {}
        self.held: Set[int] = set()
        self.placed_order: list = []       # blocks that entered the assembly
        self.toppled: Set[int] = set()     # blocks that fell off the structure
        self.rng = rng
        self._spawn(n_blocks, rng)

    def _spawn(self, n: int, rng: np.random.Generator):
        """Scatter blocks (lying) in a supply strip in front of the workspace."""
        pts, tries = [], 0
        while len(pts) < n:
            tries += 1
            if tries > 500:          # greedy sampling got stuck: start over
                pts, tries = [], 0
            p = np.array([rng.uniform(-0.34, 0.34), rng.uniform(-0.40, -0.22)])
            if all(np.linalg.norm(p - q) > 0.13 for q in pts):
                pts.append(p)
        for i, p in enumerate(pts, start=1):
            R = G.canonical_rotation(G.resting_rotation(G.LIE, rng.uniform(-np.pi, np.pi)))
            self.blocks[i] = G.make_pose(R, [p[0], p[1], G.BLOCK_DIMS[2] / 2])

    def free_blocks(self):
        return [b for b in self.blocks if b not in self.held and b not in self.placed_order]

    def placed(self) -> Dict[int, np.ndarray]:
        return {b: self.blocks[b] for b in self.placed_order if b not in self.held}

    def grasp(self, b: int):
        self.held.add(b)
        if b not in self.placed_order:
            self.placed_order.append(b)

    def release(self, b: int, T: np.ndarray) -> str:
        """Drop block b from pose T; it settles flat on the highest surface below.

        Returns "ok", "fell" (unsupported on top of other blocks) for logging.
        """
        self.held.discard(b)
        R = G.settle_rotation(T[:3, :3])
        half = G.vertical_extent(R) / 2
        foot = G.footprint_corners(G.make_pose(R, T[:3, 3]))
        rest, supports = 0.0, []
        for o, To in self.blocks.items():
            if o == b or o in self.held:
                continue
            top = To[2, 3] + G.vertical_extent(To[:3, :3]) / 2
            if G.quads_overlap(foot, G.footprint_corners(To)):
                if top > rest + 1e-4:
                    rest, supports = top, [To]
                elif abs(top - rest) <= 1e-4:
                    supports.append(To)
        # Releasing a block in the air or tilted makes it bounce/slide a little.
        # Snapping (M2/M3) releases it flat and in contact, so this is ~zero there.
        drop = abs(T[2, 3] - (rest + half))
        tilt = G.rotation_angle(T[:3, :3], R) if G.rotation_angle(T[:3, :3], R) < np.pi / 4 else 0.0
        sigma = SLIDE_PER_DROP * drop + SLIDE_PER_TILT * tilt
        p = T[:3, 3].copy()
        if sigma > 1e-5:
            p[:2] += self.rng.normal(0, sigma, 2)
            R = G.canonical_rotation(G.rotz(self.rng.normal(0, YAW_PER_SLIDE * sigma)) @ R)
        Tn = G.make_pose(R, [p[0], p[1], rest + half])
        if rest > 0 and not supported(Tn, supports):
            # Topples off: ends up lying on the table next to where it was dropped.
            Rl = G.canonical_rotation(G.resting_rotation(G.LIE, G.yaw_of(R)))
            p = T[:2, 3] + np.array([0.08, -0.06])
            self.blocks[b] = G.make_pose(Rl, [p[0], p[1], G.BLOCK_DIMS[2] / 2])
            self.toppled.add(b)
            return "fell"
        self.blocks[b] = Tn
        return "ok"

    def surface_below(self, T_obj: np.ndarray, exclude: int) -> Optional[tuple]:
        """Highest support surface under an object held at T_obj: (top_z, support_pose|None)."""
        foot = G.footprint_corners(G.make_pose(G.settle_rotation(T_obj[:3, :3]), T_obj[:3, 3]))
        best = (0.0, None)
        for o, To in self.blocks.items():
            if o == exclude or o in self.held:
                continue
            top = To[2, 3] + G.vertical_extent(To[:3, :3]) / 2
            if top > best[0] and G.quads_overlap(foot, G.footprint_corners(To)):
                best = (top, To)
        return best
