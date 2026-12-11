r"""Demonstration CLI of experiment 8 (read-only; development matches only).

Shows, for one canonical row, the event history, the spatial features of the current event and the
OUT-OF-FOLD next-event distributions of a history-only model and its spatial counterpart (the
stored predictions of the outer fold in which the match was held out - never a model that saw the
match), plus the observed next event.

Final-test matches are refused BEFORE any data is read: the id is checked against
results/markov_hmm_pilot/split_manifest.json.

Examples:
  .venv/bin/python scripts/spatial_experiment8/demo_predict.py --list-matches 5
  .venv/bin/python scripts/spatial_experiment8/demo_predict.py --match-id 3795220 --position 100
  .venv/bin/python scripts/spatial_experiment8/demo_predict.py --row-id 142017 --family MLR --window H1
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


def final_test_ids() -> set[int]:
    m = json.loads(SPLIT_MANIFEST.read_text())
    ids = m.get("final_test_match_ids") or m.get("final_test", {}).get("match_ids") or m.get("test_match_ids")
    if not ids:
        raise RuntimeError("cannot read the final-test match ids from the split manifest")
    return {int(i) for i in ids}


def refuse_final_test(match_id: int) -> None:
    if int(match_id) in final_test_ids():
        sys.exit(f"REFUSED: match {match_id} belongs to the held-out final test set and is never loaded.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--match-id", type=int)
    g.add_argument("--row-id", type=int)
    g.add_argument("--list-matches", type=int, metavar="N", help="list N development match ids")
    ap.add_argument("--position", type=int, default=0, help="row position within the match (with --match-id)")
    ap.add_argument("--family", default="XGB", choices=["XGB", "MLR"])
    ap.add_argument("--window", default="H5", choices=["H1", "H2", "H5"])
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args(argv)
    if a.match_id is not None:
        refuse_final_test(a.match_id)          # before anything else is read

    import pandas as pd
    from src.spatial_experiment8 import data as D
    from src.spatial_experiment8 import evaluation as V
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
    cfgs = [a.window, f"{a.window}+S-GEO"]
    probs = {}
    for c in cfgs:
        d = V.checkpoint_root("primary", a.family, c) / f"fold{k}"
        if not (d / "meta.json").exists():
            sys.exit(f"checkpoint {d} not available yet")
        meta = json.loads((d / "meta.json").read_text())
        p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
        if not meta.get("complete"):
            sys.exit(f"checkpoint {d} incomplete")
        probs[c] = p[int(np.where(rid == row.row_id)[0][0])]
    feats = pd.read_parquet(D.FEATURE_TABLE, filters=[("row_id", "==", int(row.row_id))]).iloc[0]

    print(f"match {row.match_id}  period {row.period}  index {row.current_index}  row {row.row_id}  "
          f"(outer fold {k}: predictions from models trained WITHOUT this match)")
    hist = [row[c] for c in ("e_tm4", "e_tm3", "e_tm2", "e_tm1", "e_t")]
    print("history e_{t-4..t}:", " → ".join(CLASSES[int(h)] if 0 <= int(h) < 15 else "<START>" for h in hist))
    print("\nspatial features of the current event (S-GEO + S-VIS):")
    for f in FEATURES:
        v = feats[f["name"]]
        print(f"  {f['group']:<14} {f['name']:<44} {v if isinstance(v, str) else f'{float(v):.3f}'} {f['units']}")
    print(f"\nnext-event distribution ({a.family}, out-of-fold), top {a.top}:")
    print(f"  {'class':<20}{cfgs[0]:>12}{cfgs[1]:>14}")
    order = np.argsort(-probs[cfgs[1]])[: a.top]
    for j in order:
        print(f"  {CLASSES[j]:<20}{probs[cfgs[0]][j]:>12.3f}{probs[cfgs[1]][j]:>14.3f}")
    y = int(row.target_class_id)
    print(f"\nobserved next event: {CLASSES[y]}   p = {probs[cfgs[0]][y]:.3f} ({cfgs[0]}) vs "
          f"{probs[cfgs[1]][y]:.3f} ({cfgs[1]}); log-loss contribution "
          f"{-np.log(probs[cfgs[0]][y]):.3f} vs {-np.log(probs[cfgs[1]][y]):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
