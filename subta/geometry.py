"""Small SE(3) helpers (NumPy only) used across the demo."""
from __future__ import annotations

import numpy as np

# Block dimensions (x = long, y = mid, z = short), metres. The paper does not give
# the block size; these are Jenga-like proportions.
BLOCK_DIMS = np.array([0.12, 0.04, 0.024])

WORLD_Z = np.array([0.0, 0.0, 1.0])


def rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# The three discrete resting poses used by the paper (Table I).
STAND, LIE, SIDE_LIE = 1, 2, 3
ORI_NAMES = {0: "-", STAND: "Stand", LIE: "Lie", SIDE_LIE: "Side-lie"}


def resting_rotation(ori: int, yaw: float) -> np.ndarray:
    """Rotation for a block resting in a discrete pose, then yawed about world z."""
    if ori == LIE:          # short axis (body z) vertical
        base = np.eye(3)
    elif ori == SIDE_LIE:   # mid axis (body y) vertical
        base = rotx(np.pi / 2)
    elif ori == STAND:      # long axis (body x) vertical
        base = roty(-np.pi / 2)
    else:
        raise ValueError(ori)
    return rotz(yaw) @ base


def make_pose(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


# Boxes are symmetric under 180 deg rotations about their body axes.
_SYM = [np.eye(3), rotx(np.pi), roty(np.pi), rotz(np.pi)]


def canonical_rotation(R: np.ndarray) -> np.ndarray:
    """Pick the symmetric-equivalent rotation closest to identity.

    Identical boxes have four equivalent rotations. Canonicalising lets relative
    transforms (used by the planner) avoid mirrored targets.
    """
    variants = [R @ S for S in _SYM]
    up = int(np.argmax(np.abs(R.T @ WORLD_Z)))
    fr = max((i for i in range(3) if i != up), key=lambda k: BLOCK_DIMS[k])
    fdir = front_axis(R)

    def score(V):
        # Up-axis points +z and the front axis points along the canonical
        # front direction; robust to small pose noise (unlike max-trace).
        return V[:, up] @ WORLD_Z + V[:2, fr] @ fdir[:2]

    return max(variants, key=score)


def canonical_pose(T: np.ndarray) -> np.ndarray:
    return make_pose(canonical_rotation(T[:3, :3]), T[:3, 3])


def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle (rad) of Ra^T Rb."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def symmetric_rotation_error(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Orientation error between two boxes, modulo box symmetry (rad)."""
    return min(rotation_angle(Ra, Rb @ S) for S in _SYM)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (x, y, z, w)."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q) * (1 if q[3] >= 0 else -1)


def pose_to_vec(T: np.ndarray) -> np.ndarray:
    """SE(3) -> 7-vector (position, quaternion xyzw)."""
    return np.concatenate([T[:3, 3], mat_to_quat(T[:3, :3])])


def discrete_orientation(R: np.ndarray) -> int:
    """Which body axis points up -> Stand / Side-lie / Lie."""
    up = np.abs(R.T @ WORLD_Z)  # |cos| between each body axis and world z
    axis = int(np.argmax(up))
    return {0: STAND, 1: SIDE_LIE, 2: LIE}[axis]


def vertical_extent(R: np.ndarray) -> float:
    """Height of the box's axis-aligned bounding box."""
    return float(np.abs(R[2, :]) @ BLOCK_DIMS)


def front_axis(R: np.ndarray) -> np.ndarray:
    """Unit horizontal direction of the longest body axis that is not vertical.

    Direction is canonicalised (positive x, else positive y) so left/right is
    well defined in the viewer frame.
    """
    up = int(np.argmax(np.abs(R.T @ WORLD_Z)))
    cand = [i for i in range(3) if i != up]
    i = max(cand, key=lambda k: BLOCK_DIMS[k])
    a = R[:, i].copy()
    a[2] = 0.0
    a /= np.linalg.norm(a) + 1e-12
    # Point it along +x if it is mostly along x, else along +y (robust to noise).
    if (abs(a[0]) >= abs(a[1]) and a[0] < 0) or (abs(a[0]) < abs(a[1]) and a[1] < 0):
        a = -a
    return a


def footprint_corners(T: np.ndarray) -> np.ndarray:
    """XY corners of the block's horizontal footprint (4 x 2)."""
    R, p = T[:3, :3], T[:3, 3]
    up = int(np.argmax(np.abs(R.T @ WORLD_Z)))
    i, j = [k for k in range(3) if k != up]
    ex = R[:2, i] * BLOCK_DIMS[i] / 2
    ey = R[:2, j] * BLOCK_DIMS[j] / 2
    c = p[:2]
    return np.array([c + ex + ey, c + ex - ey, c - ex - ey, c - ex + ey])


def point_in_quad(pt: np.ndarray, quad: np.ndarray) -> bool:
    """Point-in-convex-polygon test (vertices in consistent winding order)."""
    signs = []
    for k in range(len(quad)):
        a, b = quad[k], quad[(k + 1) % len(quad)]
        cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
        signs.append(cross)
    signs = np.array(signs)
    return bool(np.all(signs >= -1e-9) or np.all(signs <= 1e-9))


def quads_overlap(qa: np.ndarray, qb: np.ndarray) -> bool:
    """Separating-axis test for two convex quads in 2D."""
    for quad in (qa, qb):
        for k in range(4):
            e = quad[(k + 1) % 4] - quad[k]
            n = np.array([-e[1], e[0]])
            pa, pb = qa @ n, qb @ n
            if pa.max() < pb.min() - 1e-6 or pb.max() < pa.min() - 1e-6:
                return False
    return True


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector."""
    th = rotation_angle(np.eye(3), R)
    if th < 1e-9:
        return np.zeros(3)
    if abs(th - np.pi) < 1e-6:
        # Axis from the symmetric part.
        B = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(B), 0, None))
        i = int(np.argmax(k))
        k = B[:, i] / np.sqrt(B[i, i])
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * th / (2 * np.sin(th))


def settle_rotation(R: np.ndarray) -> np.ndarray:
    """Remove tilt: snap a rotation to the nearest discrete resting pose, keep yaw."""
    ori = discrete_orientation(R)
    B = resting_rotation(ori, 0.0)
    M = R @ B.T
    yaw = np.arctan2(M[1, 0], M[0, 0])
    return canonical_rotation(resting_rotation(ori, yaw))


def yaw_of(R: np.ndarray) -> float:
    """Yaw of the block's front axis in the world frame."""
    a = front_axis(R)
    return float(np.arctan2(a[1], a[0]))


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """2D convex hull (Andrew's monotone chain), counter-clockwise."""
    P = sorted(map(tuple, np.round(pts, 9)))
    if len(P) <= 2:
        return np.array(P)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) -> rotation matrix."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def vec_to_pose(v: np.ndarray) -> np.ndarray:
    """7-vector (position, quaternion xyzw) -> SE(3)."""
    return make_pose(quat_to_mat(v[3:]), v[:3])
