r"""Planar geometry for experiment 8 (spatial features from StatsBomb 360 freeze frames).

Coordinate systems
------------------
*StatsBomb units* (SB): the nominal 120 x 80 event coordinate system; x in [0, 120] runs from the
acting team's own goal line (x = 0) to the goal line it attacks (x = 120); y in [0, 80], y = 0 is
the attacker's left touchline. The units are NOT physical metres (the system is a fixed
rectangle whatever the stadium).

*Nominal metres* (m): a declared, standardised affine transformation to a 105 m x 68 m pitch,

.. math:: x_m = x \cdot 105/120 = 0.875\,x, \qquad y_m = y \cdot 68/80 = 0.85\,y .

It is a nominal approximation (FIFA's recommended size), not a claim about any stadium. The
scaling is anisotropic, so every distance, area and angle is computed AFTER transforming all
points (actor, players, goal posts and visible-area polygons) -- never by scaling an SB distance.
Areas are in m^2. The StatsBomb goal posts (y = 36 and 44 SB) map to y_m = 30.6 and 37.4, a
nominal goal width of 6.8 m (the regulation width 7.32 m is NOT used, because the transform is
applied consistently to every coordinate; documented in mathematical_foundation.md).

All functions are pure, take numpy arrays and never mutate their inputs.
"""

from __future__ import annotations

import math

import numpy as np

SB_LENGTH, SB_WIDTH = 120.0, 80.0
PITCH_LENGTH_M, PITCH_WIDTH_M = 105.0, 68.0
SX, SY = PITCH_LENGTH_M / SB_LENGTH, PITCH_WIDTH_M / SB_WIDTH      # 0.875, 0.85
SB_GOAL_POST_Y = (36.0, 44.0)                                       # StatsBomb convention
GOAL_CENTRE_M = np.array([PITCH_LENGTH_M, PITCH_WIDTH_M / 2.0])     # (105, 34)
GOAL_POSTS_M = np.array([[PITCH_LENGTH_M, SB_GOAL_POST_Y[0] * SY],  # (105, 30.6) attacker's left post
                         [PITCH_LENGTH_M, SB_GOAL_POST_Y[1] * SY]]) # (105, 37.4) attacker's right post
PITCH_POLYGON_M = np.array([[0.0, 0.0], [PITCH_LENGTH_M, 0.0], [PITCH_LENGTH_M, PITCH_WIDTH_M], [0.0, PITCH_WIDTH_M]])
PITCH_AREA_M2 = PITCH_LENGTH_M * PITCH_WIDTH_M
EPS = 1e-9


# ----------------------------------------------------------------------------- transforms
def sb_to_metres(points: np.ndarray) -> np.ndarray:
    """(n, 2) StatsBomb units -> nominal metres."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return p * np.array([SX, SY])


def metres_to_sb(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return p / np.array([SX, SY])


def rotate_180_sb(points: np.ndarray) -> np.ndarray:
    """Point reflection through the pitch centre in SB units: (x, y) -> (120 - x, 80 - y)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([SB_LENGTH - p[:, 0], SB_WIDTH - p[:, 1]])


# ----------------------------------------------------------------------------- basic geometry
def distances(a: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Euclidean distances from point a (2,) to each row of pts (n, 2)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])


def goal_opening_angle(a: np.ndarray, posts: np.ndarray = GOAL_POSTS_M) -> float:
    r"""Angle (radians, in [0, pi]) subtended at a by the segment between the two goal posts:
    :math:`\theta = \operatorname{atan2}(|u \times v|, u \cdot v)` with u, v the vectors from a to the
    posts. atan2 is stable for tiny and obtuse angles (unlike arccos of a normalised dot product).
    Undefined (NaN) when a coincides with a post (|u| or |v| < 1e-9)."""
    u = posts[0] - a
    v = posts[1] - a
    if np.hypot(*u) < EPS or np.hypot(*v) < EPS:
        return float("nan")
    cross = u[0] * v[1] - u[1] * v[0]
    dot = u[0] * v[0] + u[1] * v[1]
    return float(math.atan2(abs(cross), dot))


def centroid(pts: np.ndarray) -> np.ndarray:
    """Arithmetic mean of the points; NaN for an empty set."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.array([np.nan, np.nan])
    return pts.mean(axis=0)


def rms_dispersion(pts: np.ndarray) -> float:
    r"""Root-mean-square distance to the centroid, :math:`\sqrt{\frac1n\sum_i \|p_i - \bar p\|^2}`
    (0 for one point, NaN for none)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return float("nan")
    c = pts.mean(axis=0)
    return float(np.sqrt(((pts - c) ** 2).sum(axis=1).mean()))


def polygon_signed_area(poly: np.ndarray) -> float:
    """Shoelace formula; positive for counter-clockwise vertex order (closing edge implied)."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def convex_hull(pts: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Andrew's monotone chain; returns the strictly convex hull vertices (counter-clockwise).
    Duplicates and collinear points are removed; fewer than 3 vertices means a degenerate hull."""
    p = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 2), axis=0)   # sorted lexicographically
    if len(p) <= 2:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= tol:
            lower.pop()
        lower.append(q)
    upper: list = []
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= tol:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def convex_hull_area(pts: np.ndarray) -> float:
    """Area of the convex hull: NaN for no point, 0 for 1-2 points or collinear points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return float("nan")
    h = convex_hull(pts)
    return abs(polygon_signed_area(h)) if len(h) >= 3 else 0.0


def point_in_polygon(pt: np.ndarray, poly: np.ndarray, tol: float = 1e-7) -> bool:
    """Even-odd ray casting; points within ``tol`` of an edge count as inside."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x, y = float(pt[0]), float(pt[1])
    n = len(p)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % n]
        # boundary test: distance to the segment
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        if math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)) <= tol:
            return True
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


def points_in_triangle(pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Boolean mask: points inside or on the closed triangle abc (sign test of the three edge
    cross products). A degenerate (zero-area) triangle contains no point."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(area2) < tol or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)

    def side(p0, p1):
        return (p1[0] - p0[0]) * (pts[:, 1] - p0[1]) - (p1[1] - p0[1]) * (pts[:, 0] - p0[0])

    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    sgn = np.sign(area2)
    return (s1 * sgn >= -tol) & (s2 * sgn >= -tol) & (s3 * sgn >= -tol)


def segments_intersect_properly(p1, p2, q1, q2, tol: float = 1e-12) -> bool:
    """Proper crossing of two segments (interiors cross; touching endpoints do not count)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
    d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
    return ((d1 > tol and d2 < -tol) or (d1 < -tol and d2 > tol)) and ((d3 > tol and d4 < -tol) or (d3 < -tol and d4 > tol))


def is_simple_polygon(poly: np.ndarray) -> bool:
    """True when no two non-adjacent edges cross properly (O(n^2); n is small)."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    n = len(p)
    if n < 3:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if segments_intersect_properly(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]):
                return False
    return True


def clip_polygon_to_rectangle(poly: np.ndarray, xmin: float, ymin: float, xmax: float, ymax: float) -> np.ndarray:
    """Sutherland-Hodgman clipping of a simple polygon against an axis-aligned rectangle (a convex
    window, for which the algorithm is exact up to zero-area degenerate edges). Returns (k, 2)."""
    out = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    for axis, bound, keep_greater in ((0, xmin, True), (0, xmax, False), (1, ymin, True), (1, ymax, False)):
        if len(out) == 0:
            break
        inp, res = out, []
        for i in range(len(inp)):
            cur, prev = inp[i], inp[i - 1]
            cur_in = cur[axis] >= bound if keep_greater else cur[axis] <= bound
            prev_in = prev[axis] >= bound if keep_greater else prev[axis] <= bound
            if cur_in != prev_in:
                t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                res.append(prev + t * (cur - prev))
            if cur_in:
                res.append(cur)
        out = np.array(res).reshape(-1, 2)
    return out


def _circle_segment_area(p: np.ndarray, q: np.ndarray, r: float) -> float:
    """Signed area of (disc of radius r at the origin) intersect (triangle O, p, q)."""
    d = q - p
    a = d @ d
    if a < 1e-30:
        return 0.0
    b = 2.0 * (p @ d)
    c = p @ p - r * r
    disc = b * b - 4 * a * c
    ts = [0.0]
    if disc > 0:
        s = math.sqrt(disc)
        for t in sorted(((-b - s) / (2 * a), (-b + s) / (2 * a))):
            if 0.0 < t < 1.0:
                ts.append(t)
    ts.append(1.0)
    total = 0.0
    for t0, t1 in zip(ts[:-1], ts[1:]):
        u, v = p + t0 * d, p + t1 * d
        mid = p + 0.5 * (t0 + t1) * d
        cross = u[0] * v[1] - u[1] * v[0]
        if mid @ mid <= r * r:
            total += 0.5 * cross                                  # straight piece inside the disc
        else:
            total += 0.5 * r * r * math.atan2(cross, u @ v)       # circular sector
    return total


def circle_polygon_intersection_area(centre: np.ndarray, r: float, poly: np.ndarray) -> float:
    r"""Exact area of disc(centre, r) intersect a SIMPLE polygon: the sum over edges of the signed
    areas of disc intersect triangle(centre, v_i, v_{i+1}) (Green's theorem decomposition)."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2) - np.asarray(centre, dtype=np.float64)
    if len(p) < 3 or r <= 0:
        return 0.0
    total = sum(_circle_segment_area(p[i], p[(i + 1) % len(p)], r) for i in range(len(p)))
    return abs(total)


def circle_pitch_area(centre: np.ndarray, r: float) -> float:
    """Area of the disc intersected with the nominal 105 x 68 pitch."""
    return circle_polygon_intersection_area(centre, r, PITCH_POLYGON_M)
