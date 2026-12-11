"""Coordinate-system audit for experiment 8 (independent of the feature code paths where possible).

On a seeded random sample of Tier B matches, re-reads the RAW events / 360 records and checks:
- raw coordinate ranges (event locations, freeze-frame points, visible-area vertices);
- attacking direction in the actor-team frame, separately per period and per current class:
  where are the actor team's goalkeeper and the opponent goalkeeper (resolved team, causal
  orientation)? In the actor-team frame the own keeper must be near x = 0, the opponent keeper
  near x = 120 SB, for attacking AND defensive actions (Pressure, Duel, Interception, Block, ...);
- whether Problem A rotations are applied to points AND polygon together (the actor-flag point
  lands on the event location after rotation);
- shots: current Shot rows lie in the attacked half.
Writes tables/coordinate_audit_*.csv and coordinate_system_audit.md (numbers part).

Usage: python -u scripts/spatial_experiment8/coordinate_audit.py [--matches 40]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.orientation_correction import ORIENTATION_UNCERTAIN, apply_correction  # noqa: E402
from src.orientation_resolution import ordered_usable_records, resolve_causal_orientations  # noqa: E402
from src.team_identity import IDENTITY_UNRESOLVED, resolve_match_team_identity  # noqa: E402
from src.spatial_experiment8.data import OUT_DIR, load_canonical, load_feature_table  # noqa: E402
from src.spatial_experiment8.extraction import load_raw_match, match_team_names  # noqa: E402
from src.spatial_experiment8.reporting import md_table  # noqa: E402

DEFENSIVE = {"Pressure", "Duel", "Interception", "Block", "Clearance", "Ball Recovery", "Goal Keeper", "Foul Committed", "50/50"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=40)
    args = ap.parse_args()
    canon = load_canonical()
    man = canon.manifest
    rng = np.random.default_rng(20261208)
    sample = sorted(rng.choice(sorted(man["match_id"].unique()), args.matches, replace=False).tolist())
    elig = set(man.loc[man["match_id"].isin(sample), "current_event_id"])
    keeper_rows, ranges = [], {"event_x": [], "event_y": [], "ff_x": [], "ff_y": [], "va_x": [], "va_y": []}
    rot_check = []
    for m in sample:
        events, frames = load_raw_match(m, canon.final_test)
        usable = ordered_usable_records(events, frames).usable_frames
        pairs = [(r.event, r.frame_360) for r in usable]
        causal = resolve_causal_orientations(pairs)
        cres = [causal[e["id"]] for e, _ in pairs]
        ident = resolve_match_team_identity(pairs, [c.orientation for c in cres], cres, match_team_names(events), events, causal=True)
        for e, raw in pairs:
            if e["id"] not in elig:
                continue
            loc = e["location"]
            ranges["event_x"].append(loc[0]); ranges["event_y"].append(loc[1])
            for p in raw["freeze_frame"]:
                ranges["ff_x"].append(p["location"][0]); ranges["ff_y"].append(p["location"][1])
            va = raw.get("visible_area") or []
            ranges["va_x"] += va[0::2]; ranges["va_y"] += va[1::2]
            o = causal[e["id"]].orientation
            if o == ORIENTATION_UNCERTAIN:
                continue
            fr = apply_correction(raw, o)
            idt = ident[e["id"]]
            team = e["team"]["name"]
            for i, p in enumerate(fr["freeze_frame"]):
                if p.get("keeper") and idt.statuses[i] != IDENTITY_UNRESOLVED:
                    keeper_rows.append({"match_id": m, "period": e["period"], "type": e["type"]["name"],
                                        "keeper_role": "own team" if idt.teams[i] == team else "opponent",
                                        "x_sb": p["location"][0], "actor_is_keeper": bool(p.get("actor"))})
            if o == "ROTATED_180":
                a = [p["location"] for p in fr["freeze_frame"] if p.get("actor")]
                raw_a = [p["location"] for p in raw["freeze_frame"] if p.get("actor")]
                if a:
                    v_raw = np.asarray(raw.get("visible_area") or [np.nan, np.nan]).reshape(-1, 2)
                    v_rot = np.asarray(fr.get("visible_area") or [np.nan, np.nan]).reshape(-1, 2)
                    rot_check.append({"d_actor_event_before": float(np.hypot(raw_a[0][0] - loc[0], raw_a[0][1] - loc[1])),
                                      "d_actor_event_after": float(np.hypot(a[0][0] - loc[0], a[0][1] - loc[1])),
                                      "polygon_rotated_with_points": bool(np.allclose(v_rot, np.column_stack(
                                          [120 - v_raw[:, 0], 80 - v_raw[:, 1]])))})
    k = pd.DataFrame(keeper_rows)
    k["own_half"] = k["x_sb"] < 60
    kt = k[~k["actor_is_keeper"]].groupby(["keeper_role", "period"]).agg(n=("x_sb", "size"), share_x_below_60=("own_half", "mean"),
                                                                         median_x_sb=("x_sb", "median")).reset_index()
    k["defensive_action"] = k["type"].isin(DEFENSIVE)
    kd = k[~k["actor_is_keeper"]].groupby(["keeper_role", "defensive_action"]).agg(n=("x_sb", "size"),
                                                                                  share_x_below_60=("own_half", "mean")).reset_index()
    kt.to_csv(OUT_DIR / "tables/coordinate_audit_keepers_by_period.csv", index=False)
    kd.to_csv(OUT_DIR / "tables/coordinate_audit_keepers_by_action.csv", index=False)
    rc = pd.DataFrame(rot_check)
    rng_t = pd.DataFrame({k2: [np.nanmin(v), np.nanmax(v)] for k2, v in ranges.items()}, index=["min", "max"]).T
    rng_t.to_csv(OUT_DIR / "tables/coordinate_audit_ranges.csv")
    f = load_feature_table(manifest=man)
    shot = man["current_class"] == "Shot"
    sp = pd.DataFrame({"period": man.loc[shot, "period"], "attacked_half": f.loc[shot, "actor_x"] > 52.5}).groupby("period").agg(
        n=("attacked_half", "size"), share_in_attacked_half=("attacked_half", "mean"))
    sp.to_csv(OUT_DIR / "tables/coordinate_audit_shots_by_period.csv")
    out = ["## Measured results (`scripts/spatial_experiment8/coordinate_audit.py`)", "",
           f"Sample: {len(sample)} Tier B matches (seed 20261208), {len(elig):,} canonical rows; shots: all {int(shot.sum()):,} "
           "canonical Shot rows.", "", "**Raw coordinate ranges (StatsBomb units)**", "", md_table(rng_t, floatfmt=".3f"), "",
           "**Goalkeepers in the actor-team frame (keeper not the actor; causal orientation and identity)**", "",
           md_table(kt, index=False), "", md_table(kd, index=False), "",
           "**Current Shot rows in the attacked half (x > 52.5 m), per period**", "", md_table(sp), "",
           f"**Problem A rotations in the sample:** {len(rc):,} rotated snapshots with an actor point; median actor-to-event-"
           f"location distance before rotation {rc.d_actor_event_before.median():.2f} SB, after {rc.d_actor_event_after.median():.4f} SB; "
           f"polygon rotated together with the points in {rc.polygon_rotated_with_points.mean():.4f} of them." if len(rc) else ""]
    (OUT_DIR / "tables/coordinate_audit_results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
