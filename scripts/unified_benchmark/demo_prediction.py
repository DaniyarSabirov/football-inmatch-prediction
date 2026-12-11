"""Study-guide demonstration: inspect one development observation and every model's prediction.

Read-only. Uses the canonical evaluation manifest (Tier B development matches only) and stored
out-of-fold predictions; refuses any match that is not in the manifest (e.g. final-test ids).

Examples
  .venv/bin/python scripts/unified_benchmark/demo_prediction.py --list-matches
  .venv/bin/python scripts/unified_benchmark/demo_prediction.py --match 3764440 --list-rows 20
  .venv/bin/python scripts/unified_benchmark/demo_prediction.py --match 3764440 --seq-pos 37 --period 1
  .venv/bin/python scripts/unified_benchmark/demo_prediction.py --random-shot
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/unified_benchmark"))

from evaluate_all import CONFIGS, load_proba  # noqa: E402
from src.unified_benchmark.data import OUT_DIR  # noqa: E402
from src.unified_benchmark.registry import CLASSES, K, SHOT  # noqa: E402

NAME = lambda v: "<START>" if v == 15 else CLASSES[v]  # noqa: E731
MATCHES = ROOT / "data/raw/statsbomb/data/matches"


def match_meta(match_id: int) -> str:
    """Competition, season, date, teams and score from the raw StatsBomb match lists (read-only)."""
    for f in sorted(MATCHES.glob("*/*.json")):
        for m in json.loads(f.read_text()):
            if int(m["match_id"]) == int(match_id):
                return (f"{m['competition']['competition_name']} {m['season']['season_name']}, {m['match_date']}: "
                        f"{m['home_team']['home_team_name']} {m.get('home_score')}–{m.get('away_score')} {m['away_team']['away_team_name']}")
    return "(metadata not found)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int)
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--seq-pos", type=int)
    ap.add_argument("--list-matches", action="store_true")
    ap.add_argument("--list-rows", type=int, default=0)
    ap.add_argument("--random-shot", action="store_true", help="pick a seeded random row whose true next event is a Shot")
    ap.add_argument("--configs", default="primary", help="'primary' or comma-separated config ids, e.g. 'XGB|H5,LSTM|H5'")
    a = ap.parse_args()
    man = pd.read_parquet(OUT_DIR / "canonical_evaluation_manifest.parquet")
    if a.list_matches:
        g = man.groupby("match_id").agg(rows=("row_id", "size"), fold=("fold_id", "first"), periods=("period", "nunique"))
        print(g.to_string())
        return
    if a.random_shot:
        row = man[man["target_class_id"] == SHOT].sample(1, random_state=20261207).iloc[0]
    else:
        if a.match is None:
            ap.error("--match is required (development Tier B match id; see --list-matches)")
        if a.match not in set(man["match_id"]):
            sys.exit(f"match {a.match} is not a Tier B development match of the canonical manifest; refused")
        sub = man[(man["match_id"] == a.match) & (man["period"] == a.period)]
        if a.list_rows:
            print(sub[["row_id", "seq_pos", "current_class", "target_class", "n_skipped_raw_events"]].head(a.list_rows).to_string(index=False))
            return
        if a.seq_pos is None:
            ap.error("--seq-pos is required (see --list-rows)")
        hit = sub[sub["seq_pos"] == a.seq_pos]
        if hit.empty:
            sys.exit("no evaluation row at that position (the current event may lack a usable 360 snapshot, or has no target)")
        row = hit.iloc[0]
    i = int(row.row_id)
    print(f"Match {row.match_id}  period {row.period}  outer fold {row.fold_id} (out-of-fold development prediction, not final test)")
    print(f"  {match_meta(row.match_id)}")
    print(f"Current event e_t : {row.current_class}  (event id {row.current_event_id}, StatsBomb index {row.current_index}, seq_pos {row.seq_pos})")
    win = [NAME(v) for v in (row.e_tm4, row.e_tm3, row.e_tm2, row.e_tm1, row.e_t)]
    print(f"Window H5 (e_t-4 .. e_t): {win}")
    print(f"  H2 uses {win[3:]}, H1 uses {win[4:]}")
    print(f"Actual next event e_t+1: {row.target_class}  (raw records skipped in between: {row.n_skipped_raw_events})\n")
    wanted = [c for c in CONFIGS if c[8]] if a.configs == "primary" else [c for c in CONFIGS if c[0] in a.configs.split(",")]
    y = int(row.target_class_id)
    out = []
    for c in wanted:
        p = load_proba(c, man)
        if p is None:
            continue
        pi = p[i]
        top = np.argsort(-pi)[:3]
        brier = float(((pi - np.eye(K)[y]) ** 2).sum())
        out.append({"config": c[0], "p(true)": pi[y], "-log p(true)": (math.inf if pi[y] == 0 else -math.log(pi[y])),
                    "Brier": brier, "argmax": CLASSES[int(pi.argmax())], "p(Shot)": pi[SHOT],
                    "top-3": ", ".join(f"{CLASSES[k]} {pi[k]:.3f}" for k in top)})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
