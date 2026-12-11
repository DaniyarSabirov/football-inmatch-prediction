r"""INDEPENDENT reference implementation of the experiment-8 spatial features (audit 1).

Deliberately imports NOTHING from ``src`` (no production geometry, extraction, registry, orientation
or identity code). Raw StatsBomb JSON is read directly; the final-test ids are read from the split
manifest and refused before any file is opened.

Reference choices (different numerical methods from production):
- roles from the raw ``teammate`` flag of each freeze-frame point (relative to the current event's
  team), actor = ``actor`` flag; only rows where the production causal identity made no correction
  and the actor flag is on the own team are compared (elsewhere the reference has no independent
  identity resolution);
- orientation: the production orientation label is an INPUT (rotation 120-x, 80-y), and is audited
  separately by an independent geometric criterion (actor point vs event location before/after);
- convex hulls: scipy.spatial.ConvexHull (Qhull); point-in-polygon / triangle: matplotlib.path;
- polygon / disc-polygon areas: dense-grid quadrature (cell 0.1 m pitch, 0.05 m discs); tolerance
  5e-3 (pitch fraction) and 1e-2 (local fractions), the grid's boundary error; all else 1e-9;
- goal angle: law of cosines (arccos), not atan2.

Output: results/.../audit/reference_feature_comparison.csv and audit/reference_feature_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.spatial import ConvexHull, QhullError

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/spatial_features_experiment8_2026-12-08/audit"
RAW = ROOT / "data/raw/statsbomb/data"
FEAT = ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet"
MAN = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
SX, SY = 105 / 120, 68 / 80
GOAL_L, GOAL_R, GOAL_C = np.array([105, 36 * SY]), np.array([105, 44 * SY]), np.array([105, 34.0])
SEED, N_MATCHES, ROWS_PER_MATCH, CELL = 424242, 40, 50, 0.05


def final_test() -> set[int]:
    return {int(i) for i in json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"]}


def grid_area(mask_fn, x0, x1, y0, y1, cell=CELL):
    xs = np.arange(x0 + cell / 2, x1, cell)
    ys = np.arange(y0 + cell / 2, y1, cell)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return mask_fn(pts).sum() * cell * cell


def ref_row(ev, fr, orientation):
    a = np.array(ev["location"], float) * [SX, SY]
    out = {"actor_x": a[0], "actor_y": a[1], "actor_distance_to_goal": np.linalg.norm(a - GOAL_C),
           "actor_distance_to_touchline": min(a[1], 68 - a[1]), "actor_distance_to_goal_line": 105 - a[0],
           "actor_distance_to_longitudinal_centerline": abs(a[1] - 34)}
    u, v = GOAL_L - a, GOAL_R - a
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    out["actor_goal_opening_angle"] = float(np.arccos(np.clip((nu ** 2 + nv ** 2 - np.sum((GOAL_R - GOAL_L) ** 2)) / (2 * nu * nv), -1, 1)))
    third = 0 if a[0] < 35 else 1 if a[0] < 70 else 2
    ch = 0 if a[1] < 18 * SY else 2 if a[1] > 62 * SY else 1
    out["actor_pitch_third"], out["actor_pitch_zone"] = third, 3 * third + ch
    rot = orientation == "ROTATED_180"
    pts, team, actor = [], [], []
    for p in fr["freeze_frame"]:
        x, y = p["location"]
        if rot:
            x, y = 120 - x, 80 - y
        pts.append((x * SX, y * SY))
        team.append(bool(p.get("teammate")))
        actor.append(bool(p.get("actor")))
    P, team, actor = np.array(pts), np.array(team), np.array(actor)
    T, O = P[team & ~actor], P[~team]
    for nm, S in (("teammate", T), ("opponent", O)):
        d = np.linalg.norm(S - a, axis=1) if len(S) else np.array([])
        plural = nm + "s"
        out[f"nearest_{nm}_distance"] = d.min() if len(d) else np.nan
        out[f"mean_distance_3_nearest_{plural}"] = np.sort(d)[:3].mean() if len(d) >= 3 else np.nan
        for r in (5, 10, 15):
            out[f"{plural}_within_{r}m"] = int((d <= r).sum())
        ahead = S[:, 0] > a[0] if len(S) else np.array([], bool)
        out[f"visible_{plural}_ahead"], out[f"visible_{plural}_behind"] = int(ahead.sum()), int((~ahead).sum())
        out[f"nearest_forward_{nm}_distance"] = d[ahead].min() if ahead.any() else np.nan
        if len(S):
            c = S.mean(0)
            out[f"visible_{nm}_centroid_x"], out[f"visible_{nm}_centroid_y"] = c
            out[f"visible_{nm}_length"] = np.ptp(S[:, 0])
            out[f"visible_{nm}_width"] = np.ptp(S[:, 1])
            out[f"visible_{nm}_dispersion"] = np.sqrt(np.mean(np.sum((S - c) ** 2, 1)))
            out[f"actor_distance_to_visible_{nm}_centroid"] = np.linalg.norm(a - c)
            try:
                out[f"visible_{nm}_convex_hull_area"] = ConvexHull(S).volume if len(S) >= 3 else 0.0
            except QhullError:
                out[f"visible_{nm}_convex_hull_area"] = 0.0          # collinear / duplicate points
        else:
            for k in ("centroid_x", "centroid_y", "length", "width", "dispersion", "convex_hull_area"):
                out[f"visible_{nm}_{k}"] = np.nan
            out[f"actor_distance_to_visible_{nm}_centroid"] = np.nan
        out[f"visible_{nm}_count"] = len(S)
    tri = MPath(np.array([a, GOAL_L, GOAL_R]))
    out["visible_opponents_in_goal_corridor"] = int(tri.contains_points(O, radius=1e-9).sum()) if len(O) else 0
    va = np.array(fr["visible_area"], float).reshape(-1, 2)
    if rot:
        va = np.column_stack([120 - va[:, 0], 80 - va[:, 1]])
    poly = MPath(va * [SX, SY])
    in_pitch = lambda q: (q[:, 0] >= 0) & (q[:, 0] <= 105) & (q[:, 1] >= 0) & (q[:, 1] <= 68)  # noqa: E731
    out["visible_area_fraction_of_pitch"] = grid_area(lambda q: poly.contains_points(q), 0, 105, 0, 68, cell=0.1) / (105 * 68)
    out["actor_inside_visible_area"] = int(poly.contains_points([a], radius=1e-6)[0] or poly.contains_points([a], radius=-1e-6)[0])
    for r in (5, 10, 15):
        disc = lambda q, r=r: np.hypot(q[:, 0] - a[0], q[:, 1] - a[1]) <= r  # noqa: E731
        box = (a[0] - r, a[0] + r, a[1] - r, a[1] + r)
        num = grid_area(lambda q: disc(q) & in_pitch(q) & poly.contains_points(q), *box)
        den = grid_area(lambda q: disc(q) & in_pitch(q), *box)
        out[f"local_visible_fraction_{r}m"] = num / den
    return out


def main():
    ft = final_test()
    man = pd.read_parquet(MAN, columns=["row_id", "match_id", "current_event_id"])
    if set(man.match_id) & ft:
        raise RuntimeError("final-test match in the canonical manifest")
    feats = pd.read_parquet(FEAT)
    rng = np.random.default_rng(SEED)
    matches = rng.choice(sorted(man.match_id.unique()), N_MATCHES, replace=False)
    rows, ori_checks = [], []
    for mid in matches:
        if int(mid) in ft:
            raise RuntimeError("final-test match selected")
        evs = {e["id"]: e for e in json.loads((RAW / "events" / f"{mid}.json").read_text())}
        frs = {f["event_uuid"]: f for f in json.loads((RAW / "three-sixty" / f"{mid}.json").read_text())}
        sub = man[man.match_id == mid].merge(feats, on=["row_id", "current_event_id"])
        for _, s in sub.iterrows():                 # independent orientation check on every row
            if s.orientation == "UNCERTAIN":
                continue
            fr = frs[s.current_event_id]
            act = [p["location"] for p in fr["freeze_frame"] if p.get("actor")]
            if act:
                loc = np.array(evs[s.current_event_id]["location"], float)
                raw = np.linalg.norm(np.array(act[0], float) - loc)
                rotd = np.linalg.norm(np.array([120 - act[0][0], 80 - act[0][1]]) - loc)
                ori_checks.append({"orientation": s.orientation, "raw_closer": raw < rotd,
                                   "dist_after": rotd if s.orientation == "ROTATED_180" else raw})
        elig = sub[(sub.orientation != "UNCERTAIN") & (sub.identity_corrected_points == 0)
                   & (sub.actor_flag_team == "own") & (sub.n_actor_flag_points == 1)
                   & (sub.visible_unresolved_player_count == 0) & (sub.n_invalid_points == 0)]
        take = elig.sample(min(ROWS_PER_MATCH, len(elig)), random_state=int(rng.integers(1 << 31)))
        for _, s in take.iterrows():
            ref = ref_row(evs[s.current_event_id], frs[s.current_event_id], s.orientation)
            for k, v in ref.items():
                rows.append({"row_id": int(s.row_id), "match_id": int(mid), "feature": k, "reference": float(v),
                             "production": float(s[k])})
    d = pd.DataFrame(rows)
    area_like = d.feature.str.contains("visible_fraction|fraction_of_pitch")
    d["abs_diff"] = (d.reference - d.production).abs()
    d["both_nan"] = d.reference.isna() & d.production.isna()
    d["tolerance"] = np.where(d.feature.str.contains("local_visible"), 1e-2, np.where(area_like, 5e-3, 1e-9))
    d["agree"] = d.both_nan | (d.abs_diff <= d.tolerance)
    d.to_csv(OUT / "reference_feature_comparison.csv", index=False)
    per = d.groupby("feature").agg(n=("agree", "size"), agree=("agree", "mean"), max_abs_diff=("abs_diff", "max")).reset_index()
    per.to_csv(OUT / "reference_feature_agreement_by_feature.csv", index=False)
    oc = pd.DataFrame(ori_checks)
    summ = {"matches": len(matches), "rows_compared": int(d.row_id.nunique()), "values_compared": len(d),
            "overall_agreement": float(d.agree.mean()), "features_below_100pct": per[per.agree < 1].to_dict("records"),
            "orientation_check": {o: {"rows": int((oc.orientation == o).sum()),
                                      "raw_actor_closer_share": float(oc[oc.orientation == o].raw_closer.mean()),
                                      "median_actor_to_location_after_sb": float(oc[oc.orientation == o].dist_after.median())}
                                  for o in ("NORMAL", "ROTATED_180")}}
    (OUT / "reference_feature_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
