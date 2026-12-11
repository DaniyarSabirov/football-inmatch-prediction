r"""Pitch figures of experiment 8 (geometry illustrations + coverage), development data only.

For a few seeded example rows of DEVELOPMENT matches, the oriented snapshot is rebuilt with the
same causal pipeline as the feature extraction (causal orientation, causal team identity, actor
exclusion, nominal metres) and drawn. As a consistency check, ``extraction.row_features`` is
recomputed for every drawn row and compared to the stored feature table (must be identical).

Figures (results/.../figures/):
- pitch_snapshot_examples.png   4 examples (Pass, Pressure, Shot, a ROTATED_180-corrected snapshot)
- pitch_local_radii.png         5/10/15 m discs, local visible fraction
- pitch_directional_geometry.png  ahead / behind split, goal corridor triangle, goal opening angle
- pitch_hulls.png               teammate / opponent convex hulls and centroids
- coverage_visible_area.png     distribution of visible-area fraction; mean visible fraction by actor zone
Writes tables/pitch_example_consistency.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.orientation_correction import apply_correction  # noqa: E402
from src.orientation_resolution import ordered_usable_records, resolve_causal_orientations  # noqa: E402
from src.spatial_experiment8 import data as D  # noqa: E402
from src.spatial_experiment8 import extraction as X  # noqa: E402
from src.spatial_experiment8 import geometry as G  # noqa: E402
from src.spatial_experiment8.registry import FEATURE_NAMES  # noqa: E402
from src.team_identity import IDENTITY_UNRESOLVED, resolve_match_team_identity  # noqa: E402

FIG, TAB = D.OUT_DIR / "figures", D.OUT_DIR / "tables"
TEAM, OPP, UNRES, ACTOR, INK, MUTED = "#257de0", "#f47230", "#9c9c9c", "#191919", "#191919", "#666666"
VIS_FILL = "#cce3fd"
SEED = 20261208


def draw_pitch(ax):
    ax.add_patch(Rectangle((0, 0), 105, 68, fill=False, lw=0.8, ec=MUTED, zorder=2))
    ax.plot([52.5, 52.5], [0, 68], lw=0.6, c=MUTED, zorder=2)
    ax.add_patch(Circle((52.5, 34), 9.15, fill=False, lw=0.6, ec=MUTED, zorder=2))
    for x0, w in ((0, 16.5), (105 - 16.5, 16.5)):
        ax.add_patch(Rectangle((x0, 34 - 20.16), w, 40.32, fill=False, lw=0.6, ec=MUTED, zorder=2))
    for t in (35, 70):
        ax.plot([t, t], [0, 68], lw=0.5, ls=":", c=MUTED, zorder=2)
    ax.plot([105, 105], [30.6, 37.4], lw=3, c=INK, solid_capstyle="butt")
    ax.set_xlim(-4, 109)
    ax.set_ylim(-4, 72)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def oriented_snapshot(event, raw_frame, orientation, identity, team_name):
    """Points (m), roles (team / opp / unresolved / actor), polygon (m) - the extraction's rules."""
    frame = apply_correction(raw_frame, orientation)
    pts, role, flag = [], [], []
    for i, p in enumerate(frame.get("freeze_frame") or []):
        if not isinstance(p, dict) or not X._pair(p.get("location")):
            continue
        pts.append(p["location"])
        role.append("unresolved" if identity.statuses[i] == IDENTITY_UNRESOLVED else
                    ("team" if identity.teams[i] == team_name else "opp"))
        flag.append(p.get("actor") is True)
    P_sb = np.asarray(pts, float).reshape(-1, 2)
    role = np.array(role, dtype=object)
    is_actor = np.array(flag, bool) & (role == "team")
    if not is_actor.any():
        cand = np.where(role == "team")[0]
        if len(cand):
            d = G.distances(np.asarray(event["location"], float), P_sb[cand])
            if d.min() <= X.ACTOR_MATCH_TOL_SB:
                is_actor[cand[int(np.argmin(d))]] = True
    role = np.where(is_actor, "actor", role)
    poly = X._polygon_sb(frame)
    return G.sb_to_metres(P_sb), role, None if poly is None else G.sb_to_metres(poly)


def load_examples(feats, man, final_test):
    """Seeded choice of example rows from development matches; returns drawing data."""
    rng = np.random.default_rng(SEED)
    wanted = [("Pass", "NORMAL"), ("Pressure", "NORMAL"), ("Shot", "NORMAL"), ("Pass", "ROTATED_180")]
    df = man[["row_id", "match_id", "current_event_id", "current_class"]].merge(
        feats[["row_id", "orientation", "teammates_within_15m", "opponents_within_15m"]], on="row_id")
    df = df[(df.teammates_within_15m >= 2) & (df.opponents_within_15m >= 2)]
    chosen = []
    for cls, ori in wanted:
        c = df[(df.current_class == cls) & (df.orientation == ori)]
        chosen.append(c.iloc[int(rng.integers(len(c)))])
    out = []
    for r in chosen:
        events, frames = X.load_raw_match(int(r.match_id), final_test)
        usable = ordered_usable_records(events, frames).usable_frames
        pairs = [(u.event, u.frame_360) for u in usable]
        causal = resolve_causal_orientations(pairs)
        cres = [causal[e["id"]] for e, _ in pairs]
        ident = resolve_match_team_identity(pairs, [c.orientation for c in cres], cres, X.match_team_names(events),
                                            events, causal=True)
        e, f = next((e, f) for e, f in pairs if e["id"] == r.current_event_id)
        c = causal[e["id"]]
        P, role, poly = oriented_snapshot(e, f, c.orientation, ident.get(e["id"]), e["team"]["name"])
        recomputed = X.row_features(e, f, c.orientation, c.resolved_by, ident.get(e["id"]), e["team"]["name"])
        stored = feats.loc[feats.row_id == r.row_id].iloc[0]
        same = all((np.isnan(recomputed[k]) and np.isnan(stored[k])) or recomputed[k] == stored[k] for k in FEATURE_NAMES
                   if isinstance(recomputed[k], (int, float, np.floating, np.integer)))
        out.append({"row": r, "event": e, "raw_orientation": c.orientation, "P": P, "role": role, "poly": poly,
                    "a": G.sb_to_metres(np.asarray(e["location"], float))[0], "stored": stored, "identical": same})
    return out


def scatter_roles(ax, P, role, a, size=28):
    for r, col, lab, mk in (("team", TEAM, "teammate", "o"), ("opp", OPP, "opponent", "o"),
                            ("unresolved", UNRES, "unresolved", "o")):
        s = role == r
        if s.any():
            ax.scatter(P[s, 0], P[s, 1], s=size, c=col, ec="white", lw=1.0, label=lab, zorder=4, marker=mk)
    ax.scatter([a[0]], [a[1]], s=size * 5, c=ACTOR, marker="*", ec="white", lw=0.8, label="actor a_t", zorder=5)


def fig_examples(ex):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, d in zip(axes.flat, ex):
        draw_pitch(ax)
        if d["poly"] is not None:
            ax.add_patch(Polygon(d["poly"], closed=True, fc=VIS_FILL, ec="none", zorder=1))
        scatter_roles(ax, d["P"], d["role"], d["a"])
        s = d["stored"]
        ori = "stored rotated 180°, rotated back causally" if d["raw_orientation"] == "ROTATED_180" else "stored in event frame"
        ax.set_title(f"{d['row'].current_class} | snapshot {ori}\n"
                     f"visible teammates {int(s.visible_teammate_count)}, opponents {int(s.visible_opponent_count)}, "
                     f"area {s.visible_area_fraction_of_pitch:.2f} of pitch", fontsize=9, color=INK, loc="left")
    axes.flat[0].legend(loc="lower left", fontsize=7, frameon=False, ncol=4, bbox_to_anchor=(0, -0.08))
    fig.suptitle("Experiment 8: oriented 360 snapshots in the actor-team frame (attacking left to right, nominal metres)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "pitch_snapshot_examples.png", dpi=170)
    plt.close(fig)


def fig_radii(d):
    fig, ax = plt.subplots(figsize=(8, 5.6))
    draw_pitch(ax)
    if d["poly"] is not None:
        ax.add_patch(Polygon(d["poly"], closed=True, fc=VIS_FILL, ec="none", zorder=1, label="visible area V_t"))
    for r in (5, 10, 15):
        ax.add_patch(Circle(d["a"], r, fill=False, ls="--", lw=0.9, ec=INK, zorder=3))
        ax.text(d["a"][0] + r * 0.71, d["a"][1] + r * 0.71, f"{r} m", fontsize=8, color=INK)
    scatter_roles(ax, d["P"], d["role"], d["a"])
    s = d["stored"]
    ax.set_title(f"S-LOCAL / S-VIS: discs D(a_t, r).  opponents within 5/10/15 m = "
                 f"{int(s.opponents_within_5m)}/{int(s.opponents_within_10m)}/{int(s.opponents_within_15m)}; "
                 f"local visible fraction = {s.local_visible_fraction_5m:.2f}/{s.local_visible_fraction_10m:.2f}/"
                 f"{s.local_visible_fraction_15m:.2f}", fontsize=8.5, loc="left")
    ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=5, bbox_to_anchor=(0, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "pitch_local_radii.png", dpi=170)
    plt.close(fig)


def fig_directional(d):
    fig, ax = plt.subplots(figsize=(8, 5.6))
    draw_pitch(ax)
    a = d["a"]
    ax.add_patch(Rectangle((a[0], 0), 105 - a[0], 68, color="#eeeeee", zorder=0))
    ax.text(a[0] + 1, 69, "ahead: x > x(a_t)", fontsize=8, color=MUTED)
    ax.text(a[0] - 1, 69, "behind", fontsize=8, color=MUTED, ha="right")
    ax.add_patch(Polygon([a, (105, 30.6), (105, 37.4)], closed=True, fc="#ec4647", alpha=0.18, ec="#ec4647", lw=0.8,
                         zorder=2, label="goal corridor triangle"))
    scatter_roles(ax, d["P"], d["role"], a)
    s = d["stored"]
    ax.set_title(f"S-DIRECTIONAL / S-ACTOR: teammates ahead {int(s.visible_teammates_ahead)}, opponents ahead "
                 f"{int(s.visible_opponents_ahead)}, opponents in corridor {int(s.visible_opponents_in_goal_corridor)},\n"
                 f"goal angle {np.degrees(s.actor_goal_opening_angle):.1f}°, distance to goal {s.actor_distance_to_goal:.1f} m",
                 fontsize=8.5, loc="left")
    ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=5, bbox_to_anchor=(0, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "pitch_directional_geometry.png", dpi=170)
    plt.close(fig)


def fig_hulls(d):
    fig, ax = plt.subplots(figsize=(8, 5.6))
    draw_pitch(ax)
    for r, col, lab in (("team", TEAM, "teammates"), ("opp", OPP, "opponents")):
        pts = d["P"][d["role"] == r]
        if len(pts) >= 3:
            h = G.convex_hull(pts)
            ax.add_patch(Polygon(h, closed=True, fc=col, alpha=0.15, ec=col, lw=1.2, zorder=2))
            c = pts.mean(axis=0)
            ax.scatter([c[0]], [c[1]], marker="X", s=70, c=col, ec="white", lw=1, zorder=5, label=f"{lab} centroid")
    scatter_roles(ax, d["P"], d["role"], d["a"])
    s = d["stored"]
    ax.set_title(f"S-SHAPE (visible subset only): hull area teammates {s.visible_teammate_convex_hull_area:.0f} m², "
                 f"opponents {s.visible_opponent_convex_hull_area:.0f} m²", fontsize=9, loc="left")
    ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=6, bbox_to_anchor=(0, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "pitch_hulls.png", dpi=170)
    plt.close(fig)


def fig_coverage(feats):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    v = feats["visible_area_fraction_of_pitch"].dropna()
    a1.hist(v, bins=60, color=TEAM, ec="white", lw=0.3)
    a1.set_xlabel("visible-area fraction of the pitch")
    a1.set_ylabel("rows")
    a1.set_title(f"Camera coverage (n = {len(v):,}; median {v.median():.2f})", fontsize=9, loc="left")
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    z = feats.groupby("actor_pitch_zone")["visible_area_fraction_of_pitch"].mean().reindex(range(9))
    n = feats.groupby("actor_pitch_zone").size().reindex(range(9))
    draw_pitch(a2)
    xb, yb = (0, 35, 70, 105), (0, 15.3, 52.7, 68)
    vmin, vmax = np.nanmin(z), np.nanmax(z)
    cmap = plt.get_cmap("Blues")
    for zone in range(9):
        t, ch = divmod(zone, 3)
        val = z[zone]
        a2.add_patch(Rectangle((xb[t], yb[ch]), xb[t + 1] - xb[t], yb[ch + 1] - yb[ch],
                               fc=cmap(0.15 + 0.7 * (val - vmin) / (vmax - vmin + 1e-12)), ec="white", lw=2, zorder=0))
        a2.text((xb[t] + xb[t + 1]) / 2, (yb[ch] + yb[ch + 1]) / 2, f"{val:.2f}\nn={n[zone]:,}", ha="center",
                va="center", fontsize=7.5, color=INK)
    a2.set_title("Mean visible-area fraction by actor zone (attacking →)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "coverage_visible_area.png", dpi=170)
    plt.close(fig)


def main():
    can = D.load_canonical()
    feats = D.load_feature_table(manifest=can.manifest)
    ex = load_examples(feats, can.manifest, can.final_test)
    pd.DataFrame([{"row_id": int(d["row"].row_id), "match_id": int(d["row"].match_id), "class": d["row"].current_class,
                   "orientation": d["raw_orientation"], "recomputed_equals_stored": d["identical"]} for d in ex]
                 ).to_csv(TAB / "pitch_example_consistency.csv", index=False)
    if not all(d["identical"] for d in ex):
        raise RuntimeError("recomputed features differ from the stored feature table")
    fig_examples(ex)
    fig_radii(ex[1])
    fig_directional(ex[2])
    fig_hulls(ex[0])
    fig_coverage(feats)
    print("pitch figures written; recomputed features identical for", len(ex), "examples")


if __name__ == "__main__":
    main()
