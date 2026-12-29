"""Experiment 11, Audit B (part 1): independent re-derivation of the canonical Tier B rows from raw StatsBomb files.

Independence: this script does NOT import the project's task builder (src/sequence_models/canonical_task.py,
v3_taxonomy.py). It re-implements the rules from the text of docs/canonical_prediction_protocol.md (sections 1-4)
directly on the raw JSON files and compares the result with
  (a) data/interim/canonical_task/actions15_360current_v1/observations.parquet (the project's canonical table), and
  (b) results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet (the evaluation manifest that
      every benchmark experiment aligns its out-of-fold predictions to).

Final-test isolation: only match ids in (development_match_ids minus pilot_match_ids) of
results/markov_hmm_pilot/split_manifest.json are opened. The final-test id list is read only to assert that it is
disjoint from the opened set; no final-test file is opened.

Output: results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/rebuild_*.{json,csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/statsbomb/data"
OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data"
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed",
           "Pressure", "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]
CID = {c: i for i, c in enumerate(CLASSES)}
START = 15
K1_SUBTYPES = {"Shot Faced", "Goal Conceded", "Penalty Conceded"}


def tier_b_ids() -> tuple[list[int], set[int]]:
    s = json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())
    dev, pilot, final = set(s["development_match_ids"]), set(s["pilot_match_ids"]), set(s["final_test_match_ids"])
    assert not (dev & final), "development and final test overlap"
    tb = sorted(dev - pilot)
    assert not (set(tb) & final)
    return tb, final


def companion(prev: dict | None, ev: dict) -> str:
    """Protocol section 3 rules, evaluated on the raw record and the immediately preceding raw record."""
    t = ev["type"]["name"]
    if t == "Goal Keeper" and ev.get("goalkeeper", {}).get("type", {}).get("name") in K1_SUBTYPES:
        return "K1"
    if prev is None:
        return ""
    same_ts = prev.get("timestamp") == ev.get("timestamp")
    linked = prev["id"] in (ev.get("related_events") or []) or ev["id"] in (prev.get("related_events") or [])
    pt = prev["type"]["name"]
    if t == "Duel" and ev.get("duel", {}).get("type", {}).get("name") == "Tackle":
        prev_ok = pt == "Dispossessed" or (pt == "Dribble" and prev.get("dribble", {}).get("outcome", {}).get("name") == "Incomplete")
        if prev_ok and same_ts and linked:
            return "K2"
    if t == "50/50" and pt == "50/50" and same_ts and linked:
        return "K3"
    return ""


def rebuild_match(mid: int) -> tuple[pd.DataFrame, dict]:
    events = json.loads((RAW / "events" / f"{mid}.json").read_text())
    p360 = RAW / "three-sixty" / f"{mid}.json"
    usable = set()
    if p360.exists():
        for fr in json.loads(p360.read_text()):
            if fr.get("freeze_frame"):
                usable.add(fr["event_uuid"])
    events = sorted(events, key=lambda e: e["index"])
    stats = {"K1": 0, "K2": 0, "K3": 0, "raw": len(events)}
    obs = []
    prev = None
    for ev in events:
        comp = companion(prev, ev)
        if comp and ev["period"] != 5:
            stats[comp] += 1
        prev_rec = prev
        prev = ev
        del prev_rec
        if ev["period"] == 5 or ev["type"]["name"] not in CID or comp:
            continue
        obs.append((mid, ev["period"], ev["index"], ev["id"], CID[ev["type"]["name"]], ev["id"] in usable))
    o = pd.DataFrame(obs, columns=["match_id", "period", "index", "event_id", "symbol_id", "usable_360"])
    o["seq_pos"] = o.groupby("period").cumcount()
    g = o.groupby("period")
    o["target_id"] = g["symbol_id"].shift(-1)
    o["target_event_id"] = g["event_id"].shift(-1)
    for lag in range(1, 5):
        o[f"e_tm{lag}"] = g["symbol_id"].shift(lag).fillna(START).astype(int)
    o["target_has_360"] = o["target_event_id"].isin(usable)
    return o, stats


def main() -> int:
    t0 = time.time()
    tb, final = tier_b_ids()
    frames, comp = [], {"K1": 0, "K2": 0, "K3": 0, "raw": 0}
    for mid in tb:
        o, s = rebuild_match(mid)
        frames.append(o)
        for k in comp:
            comp[k] += s[k]
    obs = pd.concat(frames, ignore_index=True)
    rows = obs[obs["target_id"].notna() & obs["usable_360"]].copy()
    rows["target_id"] = rows["target_id"].astype(int)
    n_trans = int(obs["target_id"].notna().sum())

    # ---------------------------------------------------------------- compare with the project's tables
    canon = pd.read_parquet(ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet")
    canon_b = canon[canon["tier"] == "tier_b"]
    man = pd.read_parquet(ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet")
    checks = {}
    checks["tier_b_matches_opened"] = len(tb)
    checks["final_test_ids_opened"] = len(set(tb) & final)
    checks["observations_rebuild"] = len(obs)
    checks["observations_project"] = len(canon_b)
    checks["transitions_rebuild"] = n_trans
    checks["eligible_rows_rebuild"] = len(rows)
    checks["eligible_rows_project_table"] = int(canon_b["row_eligible"].sum())
    checks["eligible_rows_manifest"] = len(man)
    checks["eligible_rows_target_without_360_rebuild"] = int((~rows["target_has_360"]).sum())
    checks["companions_removed_tier_b_rebuild"] = {k: comp[k] for k in ("K1", "K2", "K3")}
    checks["observation_event_ids_identical"] = bool(
        np.array_equal(np.sort(obs["event_id"].to_numpy()), np.sort(canon_b["event_id"].to_numpy())))
    a = rows.set_index("event_id").sort_index()
    m = man.set_index("current_event_id").sort_index()
    same_ids = a.index.equals(m.index)
    checks["row_event_ids_identical_to_manifest"] = bool(same_ids)
    if same_ids:
        checks["target_class_identical"] = bool((a["target_id"].to_numpy() == m["target_class_id"].to_numpy()).all())
        checks["target_event_identical"] = bool((a["target_event_id"].to_numpy() == m["target_event_id"].to_numpy()).all())
        checks["current_class_identical"] = bool((a["symbol_id"].to_numpy() == m["current_class_id"].to_numpy()).all())
        for lag in range(1, 5):
            checks[f"history_e_tm{lag}_identical"] = bool((a[f"e_tm{lag}"].to_numpy() == m[f"e_tm{lag}"].to_numpy()).all())
        checks["target_has_360_identical"] = bool((a["target_has_360"].to_numpy() == m["target_has_360"].to_numpy()).all())
        checks["period_identical"] = bool((a["period"].to_numpy() == m["period"].to_numpy()).all())
        checks["period5_rows"] = int((m["period"] == 5).sum())
        # no cross-boundary targets: target must be the next observation in the same match and period
        tgt = canon.set_index("event_id")[["match_id", "period"]]
        tm = tgt.loc[m["target_event_id"]]
        checks["targets_cross_match_or_period"] = int(((tm["match_id"].to_numpy() != m["match_id"].to_numpy()) |
                                                       (tm["period"].to_numpy() != m["period"].to_numpy())).sum())
    else:
        checks["rows_only_in_rebuild"] = int(len(a.index.difference(m.index)))
        checks["rows_only_in_manifest"] = int(len(m.index.difference(a.index)))
    checks["class_counts_rebuild"] = {CLASSES[i]: int(n) for i, n in rows["target_id"].value_counts().sort_index().items()}
    checks["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rebuild_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
