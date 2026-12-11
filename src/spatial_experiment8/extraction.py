r"""Causal spatial-feature extraction from raw StatsBomb events + 360 records (experiment 8).

Pipeline for one match (all steps use only the current record and EARLIER records in the
event stream, so every feature is available at the observation time of the current event):

1. ``ordered_usable_records``: events joined to a non-empty 360 freeze frame (renderer set).
2. Snapshot orientation, CAUSAL: ``orientation_resolution.resolve_causal_orientations`` (Problem A
   geometry on the record itself; earlier-only neighbour anchors; kick-off own-half rule; an
   earlier copy of the same snapshot). UNCERTAIN -> freeze-frame geometry unavailable.
   The OFFLINE resolution of the renderer (which looks ahead) is never used here.
3. Team identity, CAUSAL: ``team_identity.resolve_match_team_identity(..., causal=True)`` (copy /
   continuity / goalkeeper rules on earlier records only); UNRESOLVED points belong to neither team.
4. Frame: the oriented snapshot is in the ACTING team's attacking frame (StatsBomb event frame,
   the team of the current event attacks toward x = 120 SB in every period). No reference-team
   normalisation is applied (it is unnecessary for actor-relative features). All points,
   the actor location, the goal and the visible-area polygon are transformed together to
   nominal metres (``geometry.sb_to_metres``).
5. Roles: a point is a *teammate* if its resolved team is the current event's team, an
   *opponent* if it is the other team, *unresolved* otherwise. The actor is excluded from the
   teammates: the actor-flagged point(s) resolved to the current team; if none exists (a
   snapshot borrowed from the other team's event, or no actor flag), the teammate nearest to the
   event location within ``ACTOR_MATCH_TOL_SB`` (1 SB unit). An actor-flagged point resolved to
   the OTHER team (borrowed snapshot) is that event's actor, an opponent, and stays an opponent.

The imported orientation and identity modules are used unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.orientation_correction import ORIENTATION_ROTATED_180, ORIENTATION_UNCERTAIN, apply_correction
from src.orientation_resolution import ordered_usable_records, resolve_causal_orientations
from src.sequence_models.splits import assert_no_final_test
from src.team_identity import (IDENTITY_CORRECTED_GOALKEEPER, IDENTITY_CORRECTED_VIEW, IDENTITY_UNRESOLVED,
                               resolve_match_team_identity)
from src.utils.paths import PROJECT_ROOT

from . import geometry as G
from .registry import FEATURE_NAMES, GOALKEEPER_SENSITIVITY_COLUMNS

RAW_DIR = PROJECT_ROOT / "data/raw/statsbomb/data"
ACTOR_MATCH_TOL_SB = 1.0          # same tolerance as the production builder's duplicate-actor rule
RADII_M = (5, 10, 15)
THIRD_BOUNDS_M = (35.0, 70.0)     # = 40 / 80 SB
CHANNEL_BOUNDS_M = (18.0 * G.SY, 62.0 * G.SY)   # penalty-area side lines: 15.3 m and 52.7 m
PITCH_TOL_M = 1e-6


def load_raw_match(match_id: int, final_test: list[int] | set[int]) -> tuple[list[dict], dict[str, dict]]:
    """Raw events and 360 records of one DEVELOPMENT match (refuses final-test ids)."""
    assert_no_final_test([int(match_id)], final_test)
    events = json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    frames = json.loads((RAW_DIR / "three-sixty" / f"{match_id}.json").read_text(encoding="utf-8"))
    return events, {f["event_uuid"]: f for f in frames}


def match_team_names(events: list[dict]) -> tuple[str, str]:
    """Two team names in first-seen order (same rule as the production builder)."""
    names: list[str] = []
    for e in events:
        n = (e.get("team") or {}).get("name")
        if isinstance(n, str) and n not in names:
            names.append(n)
        if len(names) == 2:
            return names[0], names[1]
    raise ValueError(f"expected two team names, found {names}")


def _pair(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)


def _polygon_sb(frame: dict) -> np.ndarray | None:
    va = frame.get("visible_area")
    if not isinstance(va, list) or len(va) < 6 or len(va) % 2:
        return None
    try:
        return np.asarray(va, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None


def nan_features() -> dict:
    return {name: np.nan for name in FEATURE_NAMES}


def actor_features(loc_m: np.ndarray) -> dict:
    """S-ACTOR from the reference point a_t (nominal metres)."""
    x, y = float(loc_m[0]), float(loc_m[1])
    third = int(np.searchsorted(THIRD_BOUNDS_M, x, side="right"))
    channel = 0 if y < CHANNEL_BOUNDS_M[0] else (2 if y > CHANNEL_BOUNDS_M[1] else 1)
    return {
        "actor_x": x, "actor_y": y, "actor_pitch_third": third, "actor_pitch_zone": 3 * third + channel,
        "actor_distance_to_goal": float(np.hypot(*(G.GOAL_CENTRE_M - loc_m))),
        "actor_goal_opening_angle": G.goal_opening_angle(loc_m),
        "actor_distance_to_touchline": min(y, G.PITCH_WIDTH_M - y),
        "actor_distance_to_longitudinal_centerline": abs(y - G.PITCH_WIDTH_M / 2),
        "actor_distance_to_goal_line": G.PITCH_LENGTH_M - x,
    }


def _nearest(d: np.ndarray) -> float:
    return float(d.min()) if len(d) else float("nan")


def _mean3(d: np.ndarray) -> float:
    return float(np.sort(d)[:3].mean()) if len(d) >= 3 else float("nan")


def player_features(a: np.ndarray, team_pts: np.ndarray, opp_pts: np.ndarray, opp_keeper: np.ndarray) -> dict:
    """S-LOCAL, S-DIRECTIONAL, S-SHAPE and the S-VIS counts from the role-separated point sets
    (nominal metres; the actor is already excluded from ``team_pts``)."""
    dT, dO = G.distances(a, team_pts), G.distances(a, opp_pts)
    out = {
        "nearest_opponent_distance": _nearest(dO), "nearest_teammate_distance": _nearest(dT),
        "mean_distance_3_nearest_opponents": _mean3(dO), "mean_distance_3_nearest_teammates": _mean3(dT),
    }
    for r in RADII_M:
        out[f"opponents_within_{r}m"] = int((dO <= r).sum())
        out[f"teammates_within_{r}m"] = int((dT <= r).sum())
    aheadT, aheadO = team_pts[:, 0] > a[0], opp_pts[:, 0] > a[0]
    corridor = G.points_in_triangle(opp_pts, a, G.GOAL_POSTS_M[0], G.GOAL_POSTS_M[1])
    out.update({
        "visible_teammates_ahead": int(aheadT.sum()), "visible_teammates_behind": int((~aheadT).sum()),
        "visible_opponents_ahead": int(aheadO.sum()), "visible_opponents_behind": int((~aheadO).sum()),
        "nearest_forward_teammate_distance": _nearest(dT[aheadT]), "nearest_forward_opponent_distance": _nearest(dO[aheadO]),
        "visible_opponents_in_goal_corridor": int(corridor.sum()),
    })
    for name, pts in (("teammate", team_pts), ("opponent", opp_pts)):
        c = G.centroid(pts)
        empty = len(pts) == 0
        out[f"visible_{name}_centroid_x"], out[f"visible_{name}_centroid_y"] = float(c[0]), float(c[1])
        out[f"visible_{name}_length"] = float("nan") if empty else float(np.ptp(pts[:, 0]))
        out[f"visible_{name}_width"] = float("nan") if empty else float(np.ptp(pts[:, 1]))
        out[f"visible_{name}_dispersion"] = G.rms_dispersion(pts)
        out[f"visible_{name}_convex_hull_area"] = G.convex_hull_area(pts)
        out[f"actor_distance_to_visible_{name}_centroid"] = float("nan") if empty else float(np.hypot(*(a - c)))
    out["visible_teammate_count"], out["visible_opponent_count"] = len(team_pts), len(opp_pts)
    # goalkeeper sensitivity (diagnostic only, never a model input)
    nk = ~opp_keeper
    dOn = dO[nk]
    out["nearest_opponent_distance_excl_gk"] = _nearest(dOn)
    for r in RADII_M:
        out[f"opponents_within_{r}m_excl_gk"] = int((dOn <= r).sum())
    out["visible_opponents_in_goal_corridor_excl_gk"] = int((corridor & nk).sum())
    return out


def visibility_features(a: np.ndarray, poly_m: np.ndarray | None) -> tuple[dict, dict]:
    """S-VIS polygon features and polygon quality fields."""
    q = {"polygon_n_vertices": 0 if poly_m is None else len(poly_m), "polygon_simple": False,
         "polygon_max_outside_pitch_m": np.nan, "polygon_area_m2": np.nan}
    nanv = {"visible_area_fraction_of_pitch": np.nan, "actor_inside_visible_area": np.nan,
            **{f"local_visible_fraction_{r}m": np.nan for r in RADII_M}, "visible_area_invalid": 1}
    if poly_m is None or len(poly_m) < 3:
        return nanv, q
    q["polygon_simple"] = G.is_simple_polygon(poly_m)
    q["polygon_max_outside_pitch_m"] = float(max(0.0, -poly_m[:, 0].min(), poly_m[:, 0].max() - G.PITCH_LENGTH_M,
                                                 -poly_m[:, 1].min(), poly_m[:, 1].max() - G.PITCH_WIDTH_M))
    area = abs(G.polygon_signed_area(poly_m))
    q["polygon_area_m2"] = area
    if not q["polygon_simple"] or area <= 1e-9:
        return nanv, q
    clipped = G.clip_polygon_to_rectangle(poly_m, 0.0, 0.0, G.PITCH_LENGTH_M, G.PITCH_WIDTH_M)
    out = {"visible_area_fraction_of_pitch": abs(G.polygon_signed_area(clipped)) / G.PITCH_AREA_M2,
           "actor_inside_visible_area": float(G.point_in_polygon(a, poly_m)), "visible_area_invalid": 0}
    for r in RADII_M:
        denom = G.circle_pitch_area(a, r)
        num = G.circle_polygon_intersection_area(a, r, clipped) if len(clipped) >= 3 else 0.0
        out[f"local_visible_fraction_{r}m"] = float(min(1.0, num / denom)) if denom > 1e-12 else np.nan
    return out, q


def row_features(event: dict, raw_frame: dict, orientation: str, route: str, identity, team_name: str) -> dict:
    """All features + quality fields of one current event (one canonical row)."""
    out = nan_features()
    for c in GOALKEEPER_SENSITIVITY_COLUMNS:
        out[c] = np.nan
    loc = event.get("location")
    if not _pair(loc):
        raise ValueError(f"event {event['id']} has no location")
    loc_sb = np.asarray(loc, dtype=np.float64)
    a = G.sb_to_metres(loc_sb)[0]
    out.update(actor_features(a))
    out["event_location_out_of_pitch"] = bool(not (0 <= loc_sb[0] <= 120 and 0 <= loc_sb[1] <= 80))
    out["orientation"], out["orientation_route"] = orientation, route
    ff = raw_frame.get("freeze_frame") or []
    out["n_freeze_points"] = len(ff)
    out["snapshot_orientation_unresolved"] = int(orientation == ORIENTATION_UNCERTAIN)
    if orientation == ORIENTATION_UNCERTAIN:
        out["visible_area_invalid"] = 1 if _polygon_sb(raw_frame) is None else 0
        out.update({k: np.nan for k in ("n_invalid_points", "n_actor_flag_points", "actor_point_to_event_location_sb",
                                         "n_keepers", "n_points_out_of_pitch", "n_duplicate_point_pairs",
                                         "identity_corrected_points", "polygon_n_vertices", "polygon_max_outside_pitch_m",
                                         "polygon_area_m2")})
        out.update({"actor_flag_team": "frame_unavailable", "actor_exclusion_route": "frame_unavailable", "polygon_simple": False})
        return out
    frame = apply_correction(raw_frame, orientation)       # whole snapshot rotated together (or not at all)
    ff = frame.get("freeze_frame") or []
    teams = identity.teams if identity is not None else ()
    statuses = identity.statuses if identity is not None else ()
    if len(teams) != len(ff):
        raise RuntimeError(f"identity not aligned with the freeze frame of {event['id']}")
    pts_sb, role, keeper, actor_flag = [], [], [], []
    n_invalid = 0
    for i, p in enumerate(ff):
        if not isinstance(p, dict) or not _pair(p.get("location")):
            n_invalid += 1
            continue
        pts_sb.append(p["location"])
        role.append("unresolved" if statuses[i] == IDENTITY_UNRESOLVED else ("team" if teams[i] == team_name else "opp"))
        keeper.append(p.get("keeper") is True)
        actor_flag.append(p.get("actor") is True)
    P_sb = np.asarray(pts_sb, dtype=np.float64).reshape(-1, 2)
    P = G.sb_to_metres(P_sb)
    role, keeper, actor_flag = np.array(role, dtype=object), np.array(keeper, bool), np.array(actor_flag, bool)
    is_actor = actor_flag & (role == "team")
    route_actor = "flag" if is_actor.any() else "none"
    if not is_actor.any():
        cand = np.where(role == "team")[0]
        if len(cand):
            d = G.distances(loc_sb, P_sb[cand])
            j = int(np.argmin(d))
            if d[j] <= ACTOR_MATCH_TOL_SB:
                is_actor[cand[j]] = True
                route_actor = "location_match"
    team_mask = (role == "team") & ~is_actor
    opp_mask = role == "opp"
    out.update(player_features(a, P[team_mask], P[opp_mask], keeper[opp_mask]))
    out["visible_unresolved_player_count"] = int((role == "unresolved").sum())
    poly = _polygon_sb(frame)
    vis, q = visibility_features(a, None if poly is None else G.sb_to_metres(poly))
    out.update(vis)
    out.update(q)
    # quality fields
    flagged = np.where(actor_flag)[0]
    out["n_invalid_points"] = n_invalid
    out["n_actor_flag_points"] = int(actor_flag.sum())
    out["actor_flag_team"] = ("none" if not len(flagged) else
                              "own" if (role[flagged] == "team").any() else
                              "opponent" if (role[flagged] == "opp").any() else "unresolved")
    out["actor_exclusion_route"] = route_actor
    out["actor_point_to_event_location_sb"] = float(G.distances(loc_sb, P_sb[flagged]).min()) if len(flagged) else np.nan
    out["n_keepers"] = int(keeper.sum())
    out["n_points_out_of_pitch"] = int(((P_sb[:, 0] < 0) | (P_sb[:, 0] > 120) | (P_sb[:, 1] < 0) | (P_sb[:, 1] > 80)).sum())
    if len(P_sb) > 1:
        dd = np.hypot(P_sb[:, None, 0] - P_sb[None, :, 0], P_sb[:, None, 1] - P_sb[None, :, 1])
        out["n_duplicate_point_pairs"] = int((dd[np.triu_indices(len(P_sb), 1)] < 1e-6).sum())
    else:
        out["n_duplicate_point_pairs"] = 0
    out["identity_corrected_points"] = int(sum(s in (IDENTITY_CORRECTED_VIEW, IDENTITY_CORRECTED_GOALKEEPER) for s in statuses))
    return out


def extract_match(events: list[dict], frames_by_event_id: dict[str, dict], event_ids: set[str] | None = None) -> pd.DataFrame:
    """Features for every usable 360 event of the match (or only ``event_ids``), one row each.

    Causality: the orientation and identity resolvers are run on the records given; passing a
    match truncated after any event must leave that event's features unchanged (tested)."""
    usable = ordered_usable_records(events, frames_by_event_id).usable_frames
    pairs = [(r.event, r.frame_360) for r in usable]
    causal = resolve_causal_orientations(pairs)
    cres = [causal[e["id"]] for e, _ in pairs]
    identity = resolve_match_team_identity(pairs, [c.orientation for c in cres], cres, match_team_names(events),
                                           events, causal=True)
    rows = []
    for e, f in pairs:
        if event_ids is not None and e["id"] not in event_ids:
            continue
        c = causal[e["id"]]
        feats = row_features(e, f, c.orientation, c.resolved_by, identity.get(e["id"]), e["team"]["name"])
        feats["event_id"] = e["id"]
        rows.append(feats)
    return pd.DataFrame(rows)


__all__ = ["extract_match", "row_features", "load_raw_match", "player_features", "visibility_features", "actor_features",
           "ORIENTATION_ROTATED_180"]
