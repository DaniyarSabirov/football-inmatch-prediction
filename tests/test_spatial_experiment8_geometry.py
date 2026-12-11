"""Experiment 8: geometry primitives and per-row spatial features.

Expected values are hand-calculated or come from independent references (closed-form
formulas, scipy.spatial.ConvexHull, Monte-Carlo / grid integration), never from the
production functions themselves.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from src.spatial_experiment8 import geometry as G
from src.spatial_experiment8.extraction import actor_features, player_features, visibility_features

RNG = np.random.default_rng(20261208)


# ----------------------------------------------------------------------------- transforms
def test_nominal_metre_transform_corners_and_centre():
    sb = np.array([[0, 0], [120, 80], [60, 40], [120, 36], [120, 44]], dtype=float)
    m = G.sb_to_metres(sb)
    np.testing.assert_allclose(m, [[0, 0], [105, 68], [52.5, 34], [105, 30.6], [105, 37.4]])
    np.testing.assert_allclose(G.metres_to_sb(m), sb)
    np.testing.assert_allclose(G.GOAL_POSTS_M, [[105, 30.6], [105, 37.4]])


def test_distance_uses_transformed_coordinates_not_scaled_sb_distance():
    # 10 SB units along x = 8.75 m, along y = 8.5 m: anisotropic, so distances must be taken after transforming
    a, b, c = G.sb_to_metres(np.array([[0, 0], [10, 0], [0, 10]]))
    assert G.distances(a, b[None])[0] == pytest.approx(8.75)
    assert G.distances(a, c[None])[0] == pytest.approx(8.5)


def test_rotation_180_is_an_involution_and_maps_goals():
    p = RNG.uniform([0, 0], [120, 80], size=(50, 2))
    np.testing.assert_allclose(G.rotate_180_sb(G.rotate_180_sb(p)), p)
    np.testing.assert_allclose(G.rotate_180_sb(np.array([[0, 40]])), [[120, 40]])


# ----------------------------------------------------------------------------- goal geometry
def test_goal_opening_angle_hand_calculated():
    # On the goal-line extension at the centre: angle pi (between the posts).
    assert G.goal_opening_angle(np.array([105.0, 34.0])) == pytest.approx(math.pi)
    # 11 m straight in front of the centre: 2 * atan(3.4 / 11)
    assert G.goal_opening_angle(np.array([94.0, 34.0])) == pytest.approx(2 * math.atan(3.4 / 11))
    # On the goal line outside the posts: both posts collinear on the same side -> angle 0
    assert G.goal_opening_angle(np.array([105.0, 10.0])) == pytest.approx(0.0, abs=1e-12)
    # At a post: undefined
    assert math.isnan(G.goal_opening_angle(G.GOAL_POSTS_M[0].copy()))


def test_goal_opening_angle_matches_law_of_cosines_randomly():
    for a in RNG.uniform([0, 0], [104, 68], size=(200, 2)):
        u, v = G.GOAL_POSTS_M[0] - a, G.GOAL_POSTS_M[1] - a
        lu, lv, w = np.hypot(*u), np.hypot(*v), 6.8
        ref = math.acos(np.clip((lu ** 2 + lv ** 2 - w ** 2) / (2 * lu * lv), -1, 1))
        assert G.goal_opening_angle(a) == pytest.approx(ref, abs=1e-7)


def test_goal_angle_symmetric_about_centreline():
    for a in RNG.uniform([0, 0], [104, 68], size=(50, 2)):
        b = np.array([a[0], 68 - a[1]])
        assert G.goal_opening_angle(a) == pytest.approx(G.goal_opening_angle(b), abs=1e-12)


def test_actor_features_hand_example():
    f = actor_features(np.array([94.0, 20.0]))
    assert f["actor_distance_to_goal"] == pytest.approx(math.hypot(11, 14))
    assert f["actor_distance_to_goal_line"] == pytest.approx(11)
    assert f["actor_distance_to_touchline"] == pytest.approx(20)
    assert f["actor_distance_to_longitudinal_centerline"] == pytest.approx(14)
    assert f["actor_pitch_third"] == 2 and f["actor_pitch_zone"] == 7      # attacking third, central channel (15.3 <= 20 <= 52.7)
    assert actor_features(np.array([10.0, 5.0]))["actor_pitch_zone"] == 0
    assert actor_features(np.array([35.0, 60.0]))["actor_pitch_zone"] == 5   # x = 35 m belongs to the middle third


# ----------------------------------------------------------------------------- sets
def test_centroid_dispersion_hull_hand_values():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
    np.testing.assert_allclose(G.centroid(sq), [1, 1])
    assert G.rms_dispersion(sq) == pytest.approx(math.sqrt(2))
    assert G.convex_hull_area(sq) == pytest.approx(4)
    assert G.convex_hull_area(np.vstack([sq, [[1, 1]], sq])) == pytest.approx(4)        # interior + duplicates


@pytest.mark.parametrize("pts,expected", [
    (np.zeros((0, 2)), float("nan")), (np.array([[3.0, 4.0]]), 0.0), (np.array([[0, 0], [5, 5.0]]), 0.0),
    (np.array([[0, 0], [1, 1], [2, 2], [3, 3.0]]), 0.0), (np.array([[1, 1.0]] * 5), 0.0),
])
def test_degenerate_hulls(pts, expected):
    out = G.convex_hull_area(pts)
    assert (math.isnan(out) and math.isnan(expected)) or out == expected


def test_convex_hull_area_matches_scipy_and_is_permutation_invariant():
    for _ in range(200):
        n = RNG.integers(3, 12)
        p = RNG.uniform(0, 50, size=(n, 2))
        ref = ConvexHull(p).volume
        assert G.convex_hull_area(p) == pytest.approx(ref, rel=1e-10)
        assert G.convex_hull_area(p[RNG.permutation(n)]) == pytest.approx(ref, rel=1e-10)


def test_empty_and_single_sets():
    assert np.isnan(G.centroid(np.zeros((0, 2)))).all()
    assert math.isnan(G.rms_dispersion(np.zeros((0, 2))))
    assert G.rms_dispersion(np.array([[3.0, 3.0]])) == 0.0


# ----------------------------------------------------------------------------- polygons
def test_point_in_polygon_including_boundary():
    tri = np.array([[0, 0], [10, 0], [0, 10]], dtype=float)
    assert G.point_in_polygon(np.array([1, 1.0]), tri)
    assert G.point_in_polygon(np.array([5, 5.0]), tri)          # on the hypotenuse
    assert G.point_in_polygon(np.array([0, 0.0]), tri)          # vertex
    assert not G.point_in_polygon(np.array([6, 6.0]), tri)


def test_simple_polygon_detection():
    assert G.is_simple_polygon(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))
    assert not G.is_simple_polygon(np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]]))      # bow-tie


def test_clip_polygon_to_rectangle_area():
    poly = np.array([[-10, -10], [50, -10], [50, 50], [-10, 50.0]])
    c = G.clip_polygon_to_rectangle(poly, 0, 0, 105, 68)
    assert abs(G.polygon_signed_area(c)) == pytest.approx(50 * 50)
    inside = np.array([[10, 10], [20, 10], [15, 20.0]])
    assert abs(G.polygon_signed_area(G.clip_polygon_to_rectangle(inside, 0, 0, 105, 68))) == pytest.approx(50)
    outside = np.array([[200, 200], [210, 200], [205, 210.0]])
    assert len(G.clip_polygon_to_rectangle(outside, 0, 0, 105, 68)) == 0


def test_circle_polygon_area_closed_forms():
    big = np.array([[-100, -100], [100, -100], [100, 100], [-100, 100.0]])
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, big) == pytest.approx(math.pi * 25)
    half = np.array([[0, -100], [100, -100], [100, 100], [0, 100.0]])
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, half) == pytest.approx(math.pi * 25 / 2)
    quarter = np.array([[0, 0], [100, 0], [100, 100], [0, 100.0]])
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, quarter) == pytest.approx(math.pi * 25 / 4)
    tiny = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])                  # polygon entirely in the disc
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, tiny) == pytest.approx(1.0)
    far = tiny + 50
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, far) == pytest.approx(0.0, abs=1e-12)
    # circular segment: disc r=5 cut by the half-plane x >= 3 -> r^2 acos(d/r) - d sqrt(r^2 - d^2)
    cut = np.array([[3, -100], [100, -100], [100, 100], [3, 100.0]])
    assert G.circle_polygon_intersection_area(np.zeros(2), 5, cut) == pytest.approx(25 * math.acos(3 / 5) - 3 * 4)


def test_circle_polygon_area_matches_grid_integration_and_orientation():
    xs = np.linspace(-20, 20, 1601)
    X, Y = np.meshgrid(xs, xs)
    cell = (xs[1] - xs[0]) ** 2
    from matplotlib.path import Path
    for _ in range(15):
        # random convex polygon (hull of random points)
        p = RNG.uniform(-15, 15, size=(8, 2))
        h = G.convex_hull(p)
        c, r = RNG.uniform(-5, 5, size=2), RNG.uniform(2, 12)
        inside = Path(h).contains_points(np.column_stack([X.ravel(), Y.ravel()])) & (((X.ravel() - c[0]) ** 2 + (Y.ravel() - c[1]) ** 2) <= r * r)
        ref = inside.sum() * cell
        got = G.circle_polygon_intersection_area(c, r, h)
        assert got == pytest.approx(ref, rel=0.02, abs=0.5)
        assert G.circle_polygon_intersection_area(c, r, h[::-1]) == pytest.approx(got, rel=1e-12)   # vertex order


def test_circle_pitch_area_at_corner_and_centre():
    assert G.circle_pitch_area(np.array([0.0, 0.0]), 10) == pytest.approx(math.pi * 100 / 4)
    assert G.circle_pitch_area(np.array([52.5, 34.0]), 10) == pytest.approx(math.pi * 100)
    assert G.circle_pitch_area(np.array([0.0, 34.0]), 10) == pytest.approx(math.pi * 100 / 2)


def test_points_in_triangle():
    a, b, c = np.array([0, 0.0]), np.array([10, 0.0]), np.array([0, 10.0])
    m = G.points_in_triangle(np.array([[1, 1], [5, 5], [6, 6], [-0.1, 1]], dtype=float), a, b, c)
    assert m.tolist() == [True, True, False, False]
    assert not G.points_in_triangle(np.array([[1, 0.0]]), a, a, b).any()                # degenerate


# ----------------------------------------------------------------------------- per-row features
def _set(*pts):
    return np.array(pts, dtype=float).reshape(-1, 2)


def test_player_features_hand_example():
    a = np.array([50.0, 34.0])
    team = _set([53, 34], [50, 40], [40, 34])           # distances 3, 6, 10; ahead: only the first
    opp = _set([54, 34], [50, 24], [65, 34], [90, 34])  # distances 4, 10, 15, 40; ahead: 54, 65, 90
    f = player_features(a, team, opp, np.array([False, False, False, True]))
    assert f["nearest_teammate_distance"] == pytest.approx(3)
    assert f["nearest_opponent_distance"] == pytest.approx(4)
    assert f["mean_distance_3_nearest_teammates"] == pytest.approx((3 + 6 + 10) / 3)
    assert f["mean_distance_3_nearest_opponents"] == pytest.approx((4 + 10 + 15) / 3)
    assert (f["opponents_within_5m"], f["opponents_within_10m"], f["opponents_within_15m"]) == (1, 2, 3)   # closed discs
    assert (f["teammates_within_5m"], f["teammates_within_10m"], f["teammates_within_15m"]) == (1, 3, 3)
    assert (f["visible_teammates_ahead"], f["visible_teammates_behind"]) == (1, 2)
    assert (f["visible_opponents_ahead"], f["visible_opponents_behind"]) == (3, 1)
    assert f["nearest_forward_teammate_distance"] == pytest.approx(3)
    assert f["nearest_forward_opponent_distance"] == pytest.approx(4)
    # corridor triangle (50,34)-(105,30.6)-(105,37.4): (54,34), (65,34) and (90,34) are inside
    assert f["visible_opponents_in_goal_corridor"] == 3
    assert f["visible_opponents_in_goal_corridor_excl_gk"] == 2
    assert f["visible_teammate_count"] == 3 and f["visible_opponent_count"] == 4
    assert f["visible_teammate_centroid_x"] == pytest.approx(143 / 3)
    assert f["visible_opponent_length"] == pytest.approx(40) and f["visible_opponent_width"] == pytest.approx(10)
    assert f["actor_distance_to_visible_teammate_centroid"] == pytest.approx(math.hypot(50 - 143 / 3, 34 - 36))


def test_player_features_empty_and_small_sets_are_nan_not_zero():
    a = np.array([50.0, 34.0])
    f = player_features(a, _set(), _set([60, 34], [70, 34]), np.zeros(2, bool))
    for k in ("nearest_teammate_distance", "mean_distance_3_nearest_teammates", "visible_teammate_centroid_x",
              "visible_teammate_dispersion", "visible_teammate_convex_hull_area", "nearest_forward_teammate_distance",
              "actor_distance_to_visible_teammate_centroid", "mean_distance_3_nearest_opponents"):
        assert math.isnan(f[k]), k
    assert f["visible_teammate_count"] == 0 and f["teammates_within_15m"] == 0
    assert f["visible_opponent_convex_hull_area"] == 0.0 and f["visible_opponent_length"] == pytest.approx(10)


def test_radius_boundary_is_closed():
    a = np.array([0.0, 0.0])
    f = player_features(a, _set([5, 0]), _set([0, 10], [15, 0]), np.zeros(2, bool))
    assert f["teammates_within_5m"] == 1 and f["opponents_within_10m"] == 1 and f["opponents_within_15m"] == 2


def test_player_features_permutation_invariant():
    a = np.array([40.0, 30.0])
    team, opp = RNG.uniform(0, 68, size=(9, 2)), RNG.uniform(0, 68, size=(10, 2))
    gk = np.zeros(10, bool)
    gk[3] = True
    f1 = player_features(a, team, opp, gk)
    pt, po = RNG.permutation(9), RNG.permutation(10)
    f2 = player_features(a, team[pt], opp[po], gk[po])
    for k in f1:
        assert (math.isnan(f1[k]) and math.isnan(f2[k])) or f1[k] == pytest.approx(f2[k], rel=1e-12, abs=1e-12), k


def test_distance_features_invariant_under_reflection_about_centreline():
    """Reflecting all points about y = 34 (a consistent transform) leaves every distance/count
    feature unchanged and mirrors the y-centroids."""
    a = np.array([60.0, 20.0])
    team, opp = RNG.uniform(0, 68, size=(8, 2)), RNG.uniform(0, 68, size=(9, 2))
    ref = lambda p: np.column_stack([p[..., 0], 68 - p[..., 1]]) if p.ndim == 2 else np.array([p[0], 68 - p[1]])  # noqa: E731
    f1 = player_features(a, team, opp, np.zeros(9, bool))
    f2 = player_features(ref(a), ref(team), ref(opp), np.zeros(9, bool))
    for k in f1:
        if k.endswith("centroid_y"):
            assert f2[k] == pytest.approx(68 - f1[k])
        else:
            assert f1[k] == pytest.approx(f2[k], abs=1e-9, nan_ok=True), k


def test_visibility_features_full_and_partial_coverage():
    full = G.PITCH_POLYGON_M.copy()
    v, q = visibility_features(np.array([52.5, 34.0]), full)
    assert v["visible_area_fraction_of_pitch"] == pytest.approx(1.0)
    assert v["local_visible_fraction_15m"] == pytest.approx(1.0) and v["actor_inside_visible_area"] == 1.0
    left_half = np.array([[0, 0], [52.5, 0], [52.5, 68], [0, 68.0]])
    v, _ = visibility_features(np.array([52.5, 34.0]), left_half)
    assert v["visible_area_fraction_of_pitch"] == pytest.approx(0.5)
    assert v["local_visible_fraction_5m"] == pytest.approx(0.5)
    assert v["actor_inside_visible_area"] == 1.0                     # on the boundary
    # actor at the corner: denominator = quarter disc; polygon covers the whole pitch -> 1
    v, _ = visibility_features(np.array([0.0, 0.0]), full)
    assert v["local_visible_fraction_10m"] == pytest.approx(1.0)
    # polygon partly outside the pitch is clipped to the pitch
    over = np.array([[-20, -20], [52.5, -20], [52.5, 88], [-20, 88.0]])
    v, q = visibility_features(np.array([52.5, 34.0]), over)
    assert v["visible_area_fraction_of_pitch"] == pytest.approx(0.5) and q["polygon_max_outside_pitch_m"] == pytest.approx(20)


def test_visibility_features_missing_and_invalid_polygons():
    for poly in (None, np.array([[0, 0], [1, 1.0]]), np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]])):
        v, _ = visibility_features(np.array([50.0, 30.0]), poly)
        assert v["visible_area_invalid"] == 1 and math.isnan(v["local_visible_fraction_5m"])
        assert math.isnan(v["visible_area_fraction_of_pitch"]) and math.isnan(v["actor_inside_visible_area"])
