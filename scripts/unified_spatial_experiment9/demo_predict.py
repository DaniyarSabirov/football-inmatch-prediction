r"""Demonstration CLI of experiment 9 (read-only; development matches only).

For one canonical row it shows the event history, the current event's spatial features and, for several model
families, the OUT-OF-FOLD next-event distributions of the history-only configuration H_w and its spatial
counterpart H_w+S-GEO (the stored predictions of the outer fold in which the match was held out - never a model
that saw the match), plus the observed next event and each model's log-loss contribution.

Final-test matches are refused BEFORE any data is read: the id is checked against
results/markov_hmm_pilot/split_manifest.json.

Examples:
  .venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --list-matches 5
  .venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id 3795220 --position 100
  .venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --row-id 142017 --window H1 --variants XGB MLP
  .venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id 3764440 --position 200 \
      --variants LSTM RF-mix HNB-hist-T --configs H2 H2+S-LOCAL H2+S-GEO+S-VIS --all-probs --plot /tmp/snap.png
  .venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id 3764440 --position 200 \
      --variants SMARKOV --configs H2+S-DISC-ZONE H2+S-DISC-ZP --all-probs

Without --configs the history-only window H_w and H_w+S-GEO are compared (--window). The observed next event is
read only for the retrospective display; it is never a model input (predictions are stored out-of-fold).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPLIT_MANIFEST = ROOT / "results/markov_hmm_pilot/split_manifest.json"
DEFAULT_VARIANTS = ["MARKOV", "XGB", "MLR", "MLP", "LSTM", "RF-mix", "HNB-hist-T"]


def final_test_ids() -> set[int]:
    m = json.loads(SPLIT_MANIFEST.read_text())
    ids = m.get("final_test_match_ids")
    if not ids:
        raise RuntimeError("cannot read the final-test match ids from the split manifest")
    return {int(i) for i in ids}


def refuse_final_test(match_id: int) -> None:
    if int(match_id) in final_test_ids():
        sys.exit(f"REFUSED: match {match_id} belongs to the held-out final test set and is never loaded.")


def fold_prediction(variant: str, config: str, fold: int, row) -> np.ndarray | None:
    """The stored out-of-fold distribution of one row, or None if that cell/fold is not available."""
    from src.unified_spatial_experiment9 import common as C
    from src.unified_spatial_experiment9 import sources as SRC
    s = SRC.source_of(variant, config)
    if s == "unified":
        import pandas as pd
        d = pd.read_parquet(SRC.UNIFIED_PRED / f"{SRC.UNIFIED_FILES[(variant, config)]}.parquet",
                            filters=[("event_id", "==", row.current_event_id)])
        return d[[f"p{k}" for k in range(C.K)]].to_numpy(np.float64)[0] if len(d) else None
    if s == "exp8":
        from src.spatial_experiment8 import evaluation as E8
        d = E8.checkpoint_root("primary", variant, config) / f"fold{fold}"
    else:
        d = C.ckpt_dir("primary", variant, config, fold)
    ok = C.is_complete(d) if s == "exp9" else (d / "meta.json").exists()
    if not ok:
        return None
    p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
    hit = np.where(rid == row.row_id)[0]
    return p[int(hit[0])] if len(hit) else None


def plot_snapshot(row, path):
    """Rebuild the oriented snapshot with experiment 8's causal pipeline (development match only) and draw it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    sys.path.insert(0, str(ROOT / "scripts/spatial_experiment8"))
    import figures_pitch as FP
    from src.orientation_resolution import ordered_usable_records, resolve_causal_orientations
    from src.spatial_experiment8 import extraction as X
    from src.spatial_experiment8 import geometry as G
    from src.team_identity import resolve_match_team_identity
    refuse_final_test(int(row.match_id))
    events, frames = X.load_raw_match(int(row.match_id), final_test_ids())
    pairs = [(u.event, u.frame_360) for u in ordered_usable_records(events, frames).usable_frames]
    causal = resolve_causal_orientations(pairs)
    cres = [causal[e["id"]] for e, _ in pairs]
    ident = resolve_match_team_identity(pairs, [c.orientation for c in cres], cres, X.match_team_names(events),
                                        events, causal=True)
    e, f = next((e, f) for e, f in pairs if e["id"] == row.current_event_id)
    P, role, poly = FP.oriented_snapshot(e, f, causal[e["id"]].orientation, ident.get(e["id"]), e["team"]["name"])
    fig, ax = plt.subplots(figsize=(8, 5.4))
    FP.draw_pitch(ax)
    if poly is not None:
        ax.add_patch(Polygon(poly, closed=True, fc=FP.VIS_FILL, ec="none", zorder=1, label="visible area"))
    FP.scatter_roles(ax, P, role, G.sb_to_metres(np.asarray(e["location"], float))[0])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False, fontsize=8)
    ax.set_title(f"match {row.match_id}, index {row.current_index}: current event {e['type']['name']} "
                 f"(actor team attacks left to right)", fontsize=9, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"snapshot drawn to {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--match-id", type=int)
    g.add_argument("--row-id", type=int)
    g.add_argument("--list-matches", type=int, metavar="N", help="list N development match ids")
    ap.add_argument("--position", type=int, default=0, help="row position within the match (with --match-id)")
    ap.add_argument("--window", default="H5", choices=["H1", "H2", "H5"])
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--configs", nargs="+", default=None, help="feature configurations to compare (default H_w, H_w+S-GEO)")
    ap.add_argument("--all-probs", action="store_true", help="print all 15 probabilities per (variant, configuration)")
    ap.add_argument("--plot", default=None, metavar="PNG", help="draw the current oriented 360 snapshot to this file")
    a = ap.parse_args(argv)
    if a.match_id is not None:
        refuse_final_test(a.match_id)          # before anything else is read

    import pandas as pd
    from src.spatial_experiment8 import data as D
    from src.spatial_experiment8.registry import FEATURES
    from src.unified_benchmark.evaluation import CLASSES

    man = pd.read_parquet(D.UNIFIED_MANIFEST)
    if a.list_matches:
        for mid in sorted(man.match_id.unique())[: a.list_matches]:
            print(mid, int((man.match_id == mid).sum()), "rows")
        return 0
    if a.row_id is not None:
        r = man[man.row_id == a.row_id]
        if r.empty:
            sys.exit(f"row {a.row_id} is not a canonical development row")
        refuse_final_test(int(r.match_id.iloc[0]))
        row = r.iloc[0]
    else:
        rows = man[man.match_id == a.match_id].sort_values(["period", "current_index"])
        if rows.empty:
            sys.exit(f"match {a.match_id} has no canonical development rows")
        row = rows.iloc[min(a.position, len(rows) - 1)]
    k = int(row.fold_id)
    feats = pd.read_parquet(D.FEATURE_TABLE, filters=[("row_id", "==", int(row.row_id))]).iloc[0]
    print(f"match {row.match_id}  period {row.period}  index {row.current_index}  row {row.row_id}  "
          f"(outer fold {k}: predictions from models trained WITHOUT this match)")
    hist = [row[c] for c in ("e_tm4", "e_tm3", "e_tm2", "e_tm1", "e_t")]
    print("history e_{t-4..t}:", " -> ".join(CLASSES[int(h)] if 0 <= int(h) < 15 else "<START>" for h in hist))
    print("\nspatial features of the current event (S-GEO + S-VIS):")
    for f in FEATURES:
        v = feats[f["name"]]
        print(f"  {f['group']:<14} {f['name']:<44} {v if isinstance(v, str) else f'{float(v):.3f}'} {f['units']}")

    y = int(row.target_class_id)
    cfgs = a.configs or [a.window, f"{a.window}+S-GEO"]
    table = {}
    for v in a.variants:
        for c in cfgs:
            p = fold_prediction(v, c, k, row) if c else None
            if p is not None:
                table[(v, c)] = p
    if a.all_probs and table:
        print("\nnext-event distributions (out-of-fold):")
        keys = list(table)
        print(f"  {'class':<16}" + "".join(f"{(v + ' ' + c)[:22]:>24}" for v, c in keys))
        for j in range(15):
            mark = " <- observed" if j == y else ""
            print(f"  {CLASSES[j]:<16}" + "".join(f"{table[kk][j]:>24.4f}" for kk in keys) + mark)
    print(f"\nobserved next event (retrospective only): {CLASSES[y]}")
    print(f"\n{'variant':<12}{'configuration':<26}{'p(observed)':>12}{'-log p':>10}   top class")
    for v in a.variants:
        shown = False
        for c in cfgs:
            p = table.get((v, c))
            if p is None:
                continue
            shown = True
            nl = -np.log(p[y]) if p[y] > 0 else np.inf
            print(f"{v:<12}{c:<26}{p[y]:>12.4f}{nl:>10.3f}   {CLASSES[int(np.argmax(p))]}")
        if not shown:
            print(f"{v:<12}(no completed out-of-fold predictions for {', '.join(cfgs)})")
    if a.plot:
        plot_snapshot(row, a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
