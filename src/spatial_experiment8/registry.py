r"""Machine-readable registry of the experiment-8 spatial features (single source of truth).

Notation (as in ``mathematical_foundation.md``): :math:`a_t` reference (actor) point, :math:`T_t`
visible teammates excluding the actor, :math:`O_t` visible opponents, :math:`V_t` visible-area
polygon, :math:`P` the nominal 105 m x 68 m pitch, :math:`s_t` the spatial feature vector. All
coordinates are in the ACTOR TEAM's attacking frame (the actor's team attacks toward x = 105 m)
and in nominal metres (``geometry.sb_to_metres``).

:math:`a_t` is the annotated location of the current event (StatsBomb ``location``), which the
event specification records in the acting team's attacking frame. It needs no snapshot
orientation and it coincides with the oriented freeze-frame actor point on almost every row
(measured in ``coordinate_system_audit.md``). Every distance "to the actor" is a distance to
this annotated location, NOT to the ball (360 data contain no ball coordinates).

Groups: S-ACTOR, S-LOCAL, S-DIRECTIONAL, S-SHAPE (their union is S-GEO) and S-VIS (kept
separate). Group membership is registered here; models read the columns through
``columns_of(groups)``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

GEO_GROUPS = ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE")
ALL_GROUPS = GEO_GROUPS + ("S-VIS",)

_COMMON_FF = ("360 freeze_frame of the current event, causally oriented "
              "(orientation_resolution.resolve_causal_orientations) and causally team-resolved "
              "(team_identity.resolve_match_team_identity(causal=True)); actor = annotated event location")
_FF_MISSING = "NaN when the snapshot orientation is unresolved at prediction time"


def _f(name, group, definition, units, source, missing, expected_range, limitations, coverage_dependent,
       orientation="actor-relative", kind="numeric"):
    return {"name": name, "group": group, "definition": definition, "units": units, "data_source": source,
            "missing_value_policy": missing, "expected_range": expected_range,
            "prediction_time_availability": "available at the observation time of e_t (own event record / own snapshot only)",
            "known_limitations": limitations, "depends_on_visible_area_coverage": coverage_dependent,
            "orientation": orientation, "kind": kind}


_LOC = "annotated location of the current event (StatsBomb event `location`), actor-team attacking frame"
FEATURES: list[dict] = [
    # ------------------------------------------------------------------ S-ACTOR
    _f("actor_x", "S-ACTOR", "x_m(a_t) = 0.875 * x_SB", "m", _LOC, "never missing on canonical rows (location present on all)",
       "[0, 105] (+ <= 1 m tolerance)", "annotated event location, not a ball or tracking measurement", False),
    _f("actor_y", "S-ACTOR", "y_m(a_t) = 0.85 * y_SB (0 = attacker's left touchline)", "m", _LOC, "never missing",
       "[0, 68]", "left/right asymmetric by construction (attacker's left = 0)", False),
    _f("actor_pitch_third", "S-ACTOR", "0 if x < 35; 1 if 35 <= x < 70; 2 if x >= 70 (x in m; = 40/80 SB)", "category",
       _LOC, "never missing", "{0,1,2}", "coarse; redundant given actor_x for trees", False, kind="categorical"),
    _f("actor_pitch_zone", "S-ACTOR", "3*third + channel; channel 0 if y < 15.3 m (18 SB), 1 if 15.3 <= y <= 52.7 m, 2 if y > 52.7 m (62 SB); "
       "channel boundaries are the penalty-area side lines", "category", _LOC, "never missing", "{0..8}",
       "coarse 3x3 grid; boundaries are a declared convention", False, kind="categorical"),
    _f("actor_distance_to_goal", "S-ACTOR", "|a_t - g|, g = (105, 34) attacked goal centre", "m", _LOC, "never missing",
       "[0, ~118]", "goal centre, not the nearest goal point", False),
    _f("actor_goal_opening_angle", "S-ACTOR", "atan2(|u x v|, u.v), u, v = vectors a_t -> posts (105, 30.6), (105, 37.4)", "rad",
       _LOC, "NaN only if a_t coincides with a post", "[0, pi]",
       "nominal goal width 6.8 m (8 SB units transformed), not 7.32 m; differs from the bearing to the goal centre", False),
    _f("actor_distance_to_touchline", "S-ACTOR", "min(y, 68 - y)", "m", _LOC, "never missing", "[0, 34] (negative outside the pitch)",
       "", False),
    _f("actor_distance_to_longitudinal_centerline", "S-ACTOR", "|y - 34|", "m", _LOC, "never missing", "[0, 34]", "", False),
    _f("actor_distance_to_goal_line", "S-ACTOR", "105 - x (attacked goal line)", "m", _LOC, "never missing", "[0, 105]", "", False),
    # ------------------------------------------------------------------ S-LOCAL
    _f("nearest_opponent_distance", "S-LOCAL", "min_{i in O_t} |p_i - a_t|", "m", _COMMON_FF,
       f"NaN if |O_t| = 0 (an unobserved opponent is never a player at distance 0); {_FF_MISSING}", "[0, ~125]",
       "only VISIBLE opponents; true nearest opponent may be outside V_t", True),
    _f("nearest_teammate_distance", "S-LOCAL", "min_{i in T_t} |p_i - a_t| (actor excluded)", "m", _COMMON_FF,
       f"NaN if |T_t| = 0; {_FF_MISSING}", "[0, ~125]", "only visible teammates", True),
    _f("mean_distance_3_nearest_opponents", "S-LOCAL", "mean of the 3 smallest |p_i - a_t|, i in O_t", "m", _COMMON_FF,
       f"NaN if |O_t| < 3 (undefined; not averaged over fewer); {_FF_MISSING}", "[0, ~125]", "visible opponents only", True),
    _f("mean_distance_3_nearest_teammates", "S-LOCAL", "mean of the 3 smallest |p_i - a_t|, i in T_t", "m", _COMMON_FF,
       f"NaN if |T_t| < 3; {_FF_MISSING}", "[0, ~125]", "visible teammates only", True),
    *[_f(f"opponents_within_{r}m", "S-LOCAL", f"#{{i in O_t : |p_i - a_t| <= {r}}} (closed disc)", "count", _COMMON_FF,
         f"{_FF_MISSING}; 0 is an OBSERVED-count zero (see local_visible_fraction_{r}m for coverage)", "[0, 11]",
         "lower bound of the true count when the disc is not fully visible", True) for r in (5, 10, 15)],
    *[_f(f"teammates_within_{r}m", "S-LOCAL", f"#{{i in T_t : |p_i - a_t| <= {r}}} (closed disc, actor excluded)", "count", _COMMON_FF,
         f"{_FF_MISSING}", "[0, 10]", "lower bound of the true count when the disc is not fully visible", True) for r in (5, 10, 15)],
    # ------------------------------------------------------------------ S-DIRECTIONAL
    _f("visible_teammates_ahead", "S-DIRECTIONAL", "#{i in T_t : x_i > x(a_t)}", "count", _COMMON_FF, _FF_MISSING, "[0, 10]",
       "ahead = toward the attacked goal line; with *_behind it sums to visible_teammate_count", True),
    _f("visible_teammates_behind", "S-DIRECTIONAL", "#{i in T_t : x_i <= x(a_t)}", "count", _COMMON_FF, _FF_MISSING, "[0, 10]", "", True),
    _f("visible_opponents_ahead", "S-DIRECTIONAL", "#{i in O_t : x_i > x(a_t)}", "count", _COMMON_FF, _FF_MISSING, "[0, 11]", "", True),
    _f("visible_opponents_behind", "S-DIRECTIONAL", "#{i in O_t : x_i <= x(a_t)}", "count", _COMMON_FF, _FF_MISSING, "[0, 11]", "", True),
    _f("nearest_forward_teammate_distance", "S-DIRECTIONAL", "min_{i in T_t, x_i > x(a_t)} |p_i - a_t|", "m", _COMMON_FF,
       f"NaN if no visible teammate ahead; {_FF_MISSING}", "[0, ~125]", "not a feasible-pass claim", True),
    _f("nearest_forward_opponent_distance", "S-DIRECTIONAL", "min_{i in O_t, x_i > x(a_t)} |p_i - a_t|", "m", _COMMON_FF,
       f"NaN if no visible opponent ahead; {_FF_MISSING}", "[0, ~125]", "", True),
    _f("visible_opponents_in_goal_corridor", "S-DIRECTIONAL",
       "#{i in O_t : p_i in closed triangle(a_t, left post, right post)} (the 'shooting triangle')", "count", _COMMON_FF,
       f"{_FF_MISSING}; 0 when the triangle is degenerate (a_t on the goal line)", "[0, 11]",
       "geometric corridor only; says nothing about a physically feasible shot or pass; goalkeeper included", True),
    # ------------------------------------------------------------------ S-SHAPE
    *[_f(f"visible_{team}_centroid_{ax}", "S-SHAPE", f"{ax}-coordinate of the arithmetic mean of {S}", "m", _COMMON_FF,
         f"NaN if {S} is empty; {_FF_MISSING}", "[0, 105]" if ax == "x" else "[0, 68]",
         "centroid of the VISIBLE subset, not of the team", True)
      for team, S in (("teammate", "T_t"), ("opponent", "O_t")) for ax in ("x", "y")],
    *[_f(f"visible_{team}_{q}", "S-SHAPE", f"{'max x - min x' if q == 'length' else 'max y - min y'} over {S}", "m", _COMMON_FF,
         f"NaN if {S} is empty (0 for one player); {_FF_MISSING}", "[0, 105]" if q == "length" else "[0, 68]",
         "extent of the visible subset only", True)
      for team, S in (("teammate", "T_t"), ("opponent", "O_t")) for q in ("length", "width")],
    *[_f(f"visible_{team}_dispersion", "S-SHAPE", f"sqrt(mean_i |p_i - centroid|^2) over {S} (RMS radius)", "m", _COMMON_FF,
         f"NaN if {S} is empty (0 for one player); {_FF_MISSING}", "[0, ~60]", "visible subset only", True)
      for team, S in (("teammate", "T_t"), ("opponent", "O_t"))],
    *[_f(f"visible_{team}_convex_hull_area", "S-SHAPE", f"area of the convex hull of {S} (monotone chain + shoelace)", "m^2",
         _COMMON_FF, f"NaN if {S} is empty; 0 for 1-2 players or collinear/duplicate points; {_FF_MISSING}", "[0, 7140]",
         "visible subset only", True)
      for team, S in (("teammate", "T_t"), ("opponent", "O_t"))],
    *[_f(f"actor_distance_to_visible_{team}_centroid", "S-SHAPE", f"|a_t - centroid({S})|", "m", _COMMON_FF,
         f"NaN if {S} is empty; {_FF_MISSING}", "[0, ~125]", "visible subset only", True)
      for team, S in (("teammate", "T_t"), ("opponent", "O_t"))],
    # ------------------------------------------------------------------ S-VIS
    _f("visible_area_fraction_of_pitch", "S-VIS", "Area(V_t intersect P) / Area(P)", "fraction",
       "visible_area polygon of the current snapshot (causally oriented)",
       "NaN if the polygon is missing/invalid or the orientation unresolved", "[0, 1]",
       "camera footprint: encodes broadcast camera behaviour as much as football geometry", True, orientation="frame-invariant"),
    _f("visible_teammate_count", "S-VIS", "|T_t| (actor excluded)", "count", _COMMON_FF, _FF_MISSING, "[0, 10]",
       "also recoverable from S-DIRECTIONAL (ahead + behind)", True),
    _f("visible_opponent_count", "S-VIS", "|O_t|", "count", _COMMON_FF, _FF_MISSING, "[0, 11]",
       "also recoverable from S-DIRECTIONAL (ahead + behind)", True),
    _f("visible_unresolved_player_count", "S-VIS", "# freeze-frame points whose team is UNRESOLVED at prediction time", "count",
       _COMMON_FF, _FF_MISSING, "[0, 22]", "identity-quality indicator", True),
    _f("actor_inside_visible_area", "S-VIS", "1 if a_t in closed V_t (tolerance 1e-7 m), else 0", "binary",
       "visible_area + event location", "NaN if the polygon is missing/invalid or the orientation unresolved", "{0,1}", "", True),
    *[_f(f"local_visible_fraction_{r}m", "S-VIS",
         f"Area(D(a_t,{r}) intersect V_t intersect P) / Area(D(a_t,{r}) intersect P) (exact circle-polygon areas)", "fraction",
         "visible_area + event location", "NaN if the polygon is missing/invalid or the orientation unresolved", "[0, 1]",
         "coverage of the actor's neighbourhood; separates observed zeros from unobserved space", True) for r in (5, 10, 15)],
    _f("snapshot_orientation_unresolved", "S-VIS", "1 if the causal orientation of the snapshot is UNCERTAIN, else 0", "binary",
       "orientation_resolution.resolve_causal_orientations", "never missing", "{0,1}",
       "missingness indicator (freeze-frame geometry unavailable)", False, orientation="n/a"),
    _f("visible_area_invalid", "S-VIS", "1 if the visible_area polygon is missing, has < 3 vertices, is not simple or has zero area",
       "binary", "visible_area", "never missing", "{0,1}", "missingness indicator", False, orientation="n/a"),
]

FEATURE_NAMES = [f["name"] for f in FEATURES]
GROUP_OF = {f["name"]: f["group"] for f in FEATURES}
CATEGORICAL = tuple(f["name"] for f in FEATURES if f["kind"] == "categorical")

# Diagnostic columns stored with the feature table; NEVER model inputs.
GOALKEEPER_SENSITIVITY_COLUMNS = ("nearest_opponent_distance_excl_gk", "opponents_within_5m_excl_gk",
                                  "opponents_within_10m_excl_gk", "opponents_within_15m_excl_gk",
                                  "visible_opponents_in_goal_corridor_excl_gk")
QUALITY_COLUMNS = ("orientation", "orientation_route", "n_freeze_points", "n_invalid_points", "n_actor_flag_points",
                   "actor_flag_team", "actor_exclusion_route", "actor_point_to_event_location_sb",
                   "n_keepers", "n_points_out_of_pitch", "n_duplicate_point_pairs", "identity_corrected_points",
                   "polygon_n_vertices", "polygon_simple", "polygon_max_outside_pitch_m", "polygon_area_m2",
                   "event_location_out_of_pitch")

if len(set(FEATURE_NAMES)) != len(FEATURE_NAMES):  # pragma: no cover
    raise RuntimeError("duplicate feature name")


def columns_of(groups: tuple[str, ...] | list[str]) -> list[str]:
    """Feature columns of the given groups, in registry order. 'S-GEO' expands to its four groups."""
    expanded: list[str] = []
    for g in groups:
        expanded += list(GEO_GROUPS) if g == "S-GEO" else [g]
    unknown = set(expanded) - set(ALL_GROUPS)
    if unknown:
        raise KeyError(f"unknown feature groups {unknown}")
    return [f["name"] for f in FEATURES if f["group"] in expanded]


def write_registry(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spatial_feature_registry.json").write_text(json.dumps(
        {"version": "spatial_features_experiment8_v1", "groups": {g: columns_of([g]) for g in ALL_GROUPS},
         "S-GEO": columns_of(["S-GEO"]), "features": FEATURES,
         "diagnostic_columns_not_model_inputs": list(GOALKEEPER_SENSITIVITY_COLUMNS) + list(QUALITY_COLUMNS)},
        indent=1), encoding="utf-8")
    with open(out_dir / "spatial_feature_registry.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FEATURES[0].keys()))
        w.writeheader()
        w.writerows(FEATURES)
