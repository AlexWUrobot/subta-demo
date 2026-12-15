"""Context-dependent motion-support behaviours (paper Sec. III-C, Table II).

  #  Behaviour          Trigger                           User control        System autonomy
  1  Approach Object    intention to pick & object seen   6-DoF free          joint/speed limit
  2  Snap to Object     hand-object dist < d1             frozen              auto-drive EE to grasp
  3  Align w/ Object    snap to object done               nullspace motion    stay on grasp manifold
  4  Grasp Object       button press                      EE locked           close gripper
  5  Align w/ Surface   object grasped, on plane          on-plane motion     keep contact, no lift/tilt
  6  Unsnap Surface     controller lifted > d2            -                   safe lift
  7  Approach Surface   unsnap done                       6-DoF free          joint/speed limit
  8  Snap to Surface    hand-plane dist < d3              frozen              auto-drive to plane/target
  9  Release Object     fingers opened                    EE locked           open fingers

Operator input arrives as a rate command (twist per tick) from the VR controller.
The controller integrates it in free-motion states and ignores it in frozen
states, so there is no pose jump after an autonomous segment ("clutching").

Three modes mirror the paper's user study:
  M1  standard teleoperation: direct retargeting, no support
  M2  motion support only: snapping to objects and to *surfaces* (height, tilt,
      yaw aligned to the support), but no knowledge of where the block should go
  M3  SUBTA: M2 + task-specific support; Snap-to-Surface drives the block to the
      planner's target pose
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional

import numpy as np

from . import geometry as G
from .world import World


class Mode(str, Enum):
    M1 = "M1"
    M2 = "M2"
    M3 = "M3"


class B(str, Enum):
    APPROACH_OBJECT = "1 Approach Object"
    SNAP_TO_OBJECT = "2 Snap to Object"
    ALIGN_W_OBJECT = "3 Align w/ Object"
    GRASP_OBJECT = "4 Grasp Object"
    ALIGN_W_SURFACE = "5 Align w/ Surface"
    UNSNAP_SURFACE = "6 Unsnap Surface"
    APPROACH_SURFACE = "7 Approach Surface"
    SNAP_TO_SURFACE = "8 Snap to Surface"
    RELEASE_OBJECT = "9 Release Object"


FEEDBACK = {
    B.SNAP_TO_OBJECT: "object highlight",
    B.GRASP_OBJECT: "haptic click",
    B.ALIGN_W_SURFACE: "plane highlight",
    B.SNAP_TO_SURFACE: "plane highlight",
}


@dataclass
class Thresholds:
    d1: float = 0.05        # hand-object distance to trigger Snap to Object
    d2: float = 0.03        # controller lift to trigger Unsnap Surface
    d3: float = 0.05        # object-target distance to trigger Snap to Surface
    override: float = 0.10  # pulling this far away disengages Align w/ Object
    grasp_tol: float = 0.03 # M1: gripper must be this close to grasp
    v_max: float = 0.35     # m/s, speed limit in free motion
    w_max: float = 2.0      # rad/s
    v_auto: float = 0.30    # m/s, autonomous snapping speed
    w_auto: float = 1.5     # rad/s
    lift: float = 0.08      # m, safe lift height (must exceed d3)
    descend_speed: float = 0.03  # m/s, smoothed downward speed that arms Snap to Surface


@dataclass
class OperatorInput:
    dp: np.ndarray                  # desired translation this tick (m)
    dw: np.ndarray                  # desired rotation this tick (rotvec, rad)
    grasp: bool = False             # trigger/button press
    open: bool = False              # fingers opened
    intent: Optional[str] = None    # "pick" / "place" / None (from intent estimator)


class BehaviorController:
    def __init__(self, world: World, mode: Mode, ee_start: np.ndarray, dt: float = 0.05,
                 th: Thresholds = Thresholds(),
                 target_fn: Optional[Callable[[], Optional[np.ndarray]]] = None):
        self.world, self.mode, self.dt, self.th = world, mode, dt, th
        self.ee = ee_start.copy()
        self.state = B.APPROACH_OBJECT
        self.held: Optional[int] = None
        self.offset = np.eye(4)           # T_ee^-1 T_obj while holding
        self.snap_goal: Optional[np.ndarray] = None
        self.snap_done = False
        self.accum = np.zeros(3)          # accumulated controller motion in locked states
        self.target_fn = target_fn        # M3: planner target for the held block
        self.log: List[str] = []
        self.last_release = ""
        self._target_block: Optional[int] = None
        self.vz = 0.0                     # smoothed vertical command speed

    # ------------------------------------------------------------------ utils
    @property
    def assisted(self) -> bool:
        return self.mode in (Mode.M2, Mode.M3)

    def obj_pose(self) -> Optional[np.ndarray]:
        return None if self.held is None else self.ee @ self.offset

    def _go(self, s: B, why: str = ""):
        if s != self.state:
            fb = FEEDBACK.get(s)
            self.log.append(f"{self.state.value:>20s} -> {s.value:<20s} {why}"
                            + (f"  [feedback: {fb}]" if fb else ""))
            self.state = s
            self.accum[:] = 0

    def _free_move(self, u: OperatorInput):
        dp = u.dp.copy()
        n = np.linalg.norm(dp)
        lim = self.th.v_max * self.dt
        if n > lim:
            dp *= lim / n
        dw = u.dw.copy()
        n = np.linalg.norm(dw)
        lim = self.th.w_max * self.dt
        if n > lim:
            dw *= lim / n
        self.ee[:3, 3] += dp
        self.ee[:3, :3] = G.exp_so3(dw) @ self.ee[:3, :3]

    def _drive_towards(self, T_goal: np.ndarray) -> bool:
        """Autonomous straight-line motion of the EE toward T_goal; True when reached."""
        d = T_goal[:3, 3] - self.ee[:3, 3]
        n = np.linalg.norm(d)
        step = self.th.v_auto * self.dt
        self.ee[:3, 3] = T_goal[:3, 3] if n <= step else self.ee[:3, 3] + d * step / n
        w = G.log_so3(T_goal[:3, :3] @ self.ee[:3, :3].T)
        a = np.linalg.norm(w)
        rstep = self.th.w_auto * self.dt
        if a <= rstep:
            self.ee[:3, :3] = T_goal[:3, :3]
        else:
            self.ee[:3, :3] = G.exp_so3(w * rstep / a) @ self.ee[:3, :3]
        return n <= step and a <= rstep

    def _nearest_free_block(self):
        best, bd = None, np.inf
        for b in self.world.blocks:
            if b in self.world.held:
                continue
            d = np.linalg.norm(self.world.blocks[b][:3, 3] - self.ee[:3, 3])
            if d < bd:
                best, bd = b, d
        return best, bd

    def _surface_snap_goal(self) -> Optional[np.ndarray]:
        """Where Snap to Surface should drive the held object, or None if not triggered."""
        T_obj = self.obj_pose()
        if self.mode == Mode.M3 and self.target_fn is not None:
            tgt = self.target_fn()
            if tgt is not None:
                if np.linalg.norm(tgt[:3, 3] - T_obj[:3, 3]) < self.th.d3:
                    return tgt
                return None
        # M2 (or M3 without a target): snap onto the plane right below.
        top, support = self.world.surface_below(T_obj, exclude=self.held)
        R = G.settle_rotation(T_obj[:3, :3])
        half = G.vertical_extent(R) / 2
        if T_obj[2, 3] - half - top > self.th.d3:
            return None
        if support is not None:
            # Align yaw to the support's axes (nearest 90 deg) - "Align w/ Surface".
            rel = G.yaw_of(R) - G.yaw_of(support[:3, :3])
            snapped = G.yaw_of(support[:3, :3]) + np.round(rel / (np.pi / 2)) * (np.pi / 2)
            R = G.canonical_rotation(G.rotz(snapped - G.yaw_of(R)) @ R)
        return G.make_pose(R, [T_obj[0, 3], T_obj[1, 3], top + half])

    # ------------------------------------------------------------------- step
    def step(self, u: OperatorInput) -> np.ndarray:
        s, th = self.state, self.th

        if s == B.APPROACH_OBJECT:
            self._free_move(u)
            b, d = self._nearest_free_block()
            if self.assisted and u.intent == "pick" and b is not None and d < th.d1:
                self.snap_goal = G.canonical_pose(self.world.blocks[b])
                self._target_block = b
                self._go(B.SNAP_TO_OBJECT, f"(B{b} at {d * 100:.1f} cm < d1)")
            elif u.grasp:
                # Manual grasp is always possible (also in M2/M3), so a missed or
                # late intent estimate never blocks the operator.
                if b is not None and d < th.grasp_tol:
                    self._target_block = b
                    self._go(B.GRASP_OBJECT, "(button)")
                else:
                    self.log.append(f"{'':>20s}    grasp missed ({d * 100:.1f} cm away)")

        elif s == B.SNAP_TO_OBJECT:
            if self._drive_towards(self.snap_goal):
                self._go(B.ALIGN_W_OBJECT, "(snap done)")

        elif s == B.ALIGN_W_OBJECT:
            self.accum += u.dp
            if u.grasp:
                self._go(B.GRASP_OBJECT, "(button)")
            elif np.linalg.norm(self.accum) > th.override:
                self._go(B.APPROACH_OBJECT, "(operator override)")

        elif s == B.GRASP_OBJECT:
            b = self._target_block
            self.held = b
            self.offset = G.inv(self.ee) @ self.world.blocks[b]
            self.world.grasp(b)
            if self.assisted:
                self._go(B.ALIGN_W_SURFACE, "(grasped, on plane)")
            else:
                self._go(B.APPROACH_SURFACE, "(grasped)")

        elif s == B.ALIGN_W_SURFACE:
            # On-plane motion: x, y and yaw follow the operator; z and tilt are held.
            self.ee[:2, 3] += u.dp[:2]
            self.ee[:3, :3] = G.rotz(u.dw[2]) @ self.ee[:3, :3]
            self.accum[2] += u.dp[2]
            if self.accum[2] > th.d2:
                self.snap_goal = self.ee.copy()
                self.snap_goal[2, 3] += th.lift
                self._go(B.UNSNAP_SURFACE, f"(lifted > d2)")

        elif s == B.UNSNAP_SURFACE:
            if self._drive_towards(self.snap_goal):
                self._go(B.APPROACH_SURFACE, "(unsnap done)")

        elif s == B.APPROACH_SURFACE:
            self._free_move(u)
            # Snap only while the operator is deliberately lowering the object
            # (smoothed vertical speed), not on hand tremor during transport.
            self.vz = 0.8 * self.vz + 0.2 * u.dp[2] / self.dt
            if self.assisted and self.vz < -self.th.descend_speed:
                goal = self._surface_snap_goal()
                if goal is not None:
                    # Drive the EE so that the *object* lands on the goal pose.
                    self.snap_goal = goal @ G.inv(self.offset)
                    self.snap_done = False
                    src = ("planner target" if self.mode == Mode.M3 and self.target_fn is not None
                           and self.target_fn() is not None else "support plane")
                    self._go(B.SNAP_TO_SURFACE, f"(near {src} < d3)")
            elif u.open:
                self._go(B.RELEASE_OBJECT, "(fingers opened)")

        elif s == B.SNAP_TO_SURFACE:
            if not self.snap_done:
                self.snap_done = self._drive_towards(self.snap_goal)
            if self.snap_done and u.open:
                self._go(B.RELEASE_OBJECT, "(fingers opened)")

        elif s == B.RELEASE_OBJECT:
            b = self.held
            self.last_release = self.world.release(b, self.obj_pose())
            self.held = None
            note = "" if self.last_release == "ok" else "  !! block toppled"
            self._go(B.APPROACH_OBJECT, f"(released B{b}){note}")

        return self.ee
