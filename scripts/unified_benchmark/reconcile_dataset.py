"""B1/B2: independent reconstruction of the canonical task and the row-count reconciliation.

Rebuilds, from the raw development event table (Tier B matches only are counted):
  raw records -> 15-type records -> periods 1-4 -> companions K1-K3 removed -> observations
  -> transitions -> eligible rows (current usable 360),
both for scenarioD15 (no companion removal; experiments 2-4) and for the canonical
actions15 (K1-K3 removed), and decomposes 701,144 - 690,147 = 10,997 exactly.
Also: target alignment checks, timestamp ties, skipped raw records, duplicate ids, 360
coverage, and the canonical evaluation manifest (parquet + summary).
Writes into results/unified_benchmark_audit_2026-12-07/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sequence_models.canonical_task import (CLASSES, EXCLUDED_PERIODS, build_canonical_table, load_development_raw,  # noqa: E402
                                                load_task_spec, task_spec_for_builder)
from src.sequence_models.splits import assert_no_final_test  # noqa: E402
from src.sequence_models.tasks import NO_TARGET, build_task_table  # noqa: E402
from src.sequence_models.v3_taxonomy import companion_rules  # noqa: E402
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import ART_DIR, OUT_DIR, build_manifest, load_inputs, sha256_array  # noqa: E402

TASK = "B1 dataset / row-count reconciliation"


def main() -> None:
    P.update(TASK, "running")
    inp = load_inputs()
    spec = load_task_spec()
    raw, info = load_development_raw(spec)
    part = info["partition"]
    assert_no_final_test(raw["match_id"].unique().tolist(), part.final_test)
    tb_ids = set(inp.tier_b)
    raw = raw.sort_values(["match_id", "index"], kind="stable").reset_index(drop=True)
    # ---- canonical (actions15) rebuilt from raw, compared with the cached table
    canon = build_canonical_table(raw)
    canon_tb = canon[canon["match_id"].isin(tb_ids)].reset_index(drop=True)
    cached = inp.table.drop(columns="tier")
    same = all(bool((canon_tb[c].isna() == cached[c].isna()).all()) and
               bool((canon_tb[c][canon_tb[c].notna()].astype(str).to_numpy() == cached[c][cached[c].notna()].astype(str).to_numpy()).all())
               for c in cached.columns)   # NA-aware: NaN / <NA> at the 642 period-final rows compared as missing
    # ---- scenarioD15 (no companion removal) with the same builder
    d15 = build_task_table(raw, task_spec_for_builder())
    usable = raw.set_index("event_id")
    usable = usable["has_360"].astype(bool) & usable["has_freeze_frame"].astype(bool)
    d15["usable_360"] = d15["event_id"].map(usable).astype(bool).to_numpy()
    d15["eligible"] = (d15["target_id"].to_numpy() != NO_TARGET) & d15["usable_360"].to_numpy()
    d15_tb = d15[d15["match_id"].isin(tb_ids)].reset_index(drop=True)
    rules = companion_rules(raw)
    raw_tb = raw[raw["match_id"].isin(tb_ids)]
    rules_tb = np.asarray(rules)[raw["match_id"].isin(tb_ids).to_numpy()]
    in15 = raw_tb["type"].isin(CLASSES)
    p14 = ~raw_tb["period"].isin(EXCLUDED_PERIODS)
    comp = rules_tb != ""
    n_seq_c = canon_tb["sequence_id"].nunique()
    n_seq_d = d15_tb["sequence_id"].nunique()
    stages = [
        ("raw StatsBomb records, Tier B (304 matches, all periods)", len(raw_tb), ""),
        ("... of the 15 vocabulary types", int(in15.sum()), "Ball Receipt*, Foul Won, Dribbled Past, admin/referee records etc. skipped"),
        ("... in periods 1-4 (period 5 = shoot-out excluded)", int((in15 & p14).sum()), ""),
        ("scenarioD15 observations (no companion removal)", len(d15_tb), "experiments 2-4"),
        ("scenarioD15 sequences (match, period)", n_seq_d, ""),
        ("scenarioD15 transitions = observations - sequences", int((d15_tb["target_id"] != NO_TARGET).sum()), "Protocol A training rows (exp. 2-4)"),
        ("scenarioD15 evaluation rows (target + usable current 360)", int(d15_tb["eligible"].sum()), "historical 701,144"),
        ("companion records removed (K1-K3), 15 types, periods 1-4", int((comp & in15.to_numpy() & p14.to_numpy()).sum()),
         json.dumps({k: int(v) for k, v in pd.Series(rules_tb[comp & in15.to_numpy() & p14.to_numpy()]).value_counts().items()})),
        ("actions15 canonical observations", len(canon_tb), "historical 782,377"),
        ("actions15 sequences", n_seq_c, ""),
        ("actions15 transitions", int((canon_tb["target_id"] != NO_TARGET).sum()), "historical 781,735"),
        ("actions15 observations with usable current 360", int(canon_tb["usable_360"].sum()), ""),
        ("actions15 eligible rows (Protocol B, training = evaluation)", int(canon_tb["row_eligible"].sum()), "historical 690,147"),
        ("... of which the target event lacks a 360 snapshot", int((canon_tb["row_eligible"] & ~canon_tb["target_has_360"].fillna(False).astype(bool)).sum()), "historical 52,956"),
    ]
    # ---- decomposition of 701,144 -> 690,147
    d_el = d15_tb[d15_tb["eligible"]]
    c_el = canon_tb[canon_tb["row_eligible"]]
    comp_ids = set(raw_tb["event_id"][comp])
    d_ids, c_ids = set(d_el["event_id"]), set(c_el["event_id"])
    lost = d_ids - c_ids
    gained = c_ids - d_ids
    lost_comp = {e for e in lost if e in comp_ids}
    lost_other = lost - lost_comp
    c_last = canon_tb[canon_tb["target_id"] == NO_TARGET]["event_id"]
    lost_other_now_last = len(lost_other & set(c_last))
    tgt_d = d_el.set_index("event_id")[["target_event_id", "target_id"]]
    tgt_c = c_el.set_index("event_id")[["target_event_id", "target_id"]]
    common = sorted(d_ids & c_ids)
    changed_event = int((tgt_d.loc[common, "target_event_id"].to_numpy() != tgt_c.loc[common, "target_event_id"].to_numpy()).sum())
    changed_class = int((tgt_d.loc[common, "target_id"].to_numpy() != tgt_c.loc[common, "target_id"].to_numpy()).sum())
    rule_of = dict(zip(raw_tb["event_id"].to_numpy(), rules_tb))
    lost_rule = pd.Series([rule_of[e] for e in sorted(lost_comp)]).value_counts()
    decomposition = {
        "scenarioD15_eval_rows": len(d_ids), "actions15_eval_rows": len(c_ids), "difference": len(d_ids) - len(c_ids),
        "rows_lost_because_current_event_is_a_companion": len(lost_comp),
        "rows_lost_by_rule": {k: int(v) for k, v in lost_rule.items()},
        "rows_lost_for_another_reason": len(lost_other),
        "of_which_current_event_becomes_last_of_period_after_removal": lost_other_now_last,
        "rows_gained": len(gained),
        "rows_in_both": len(common), "rows_in_both_with_changed_target_event": changed_event,
        "rows_in_both_with_changed_target_class": changed_class,
    }
    # ---- alignment and order checks on the canonical rows
    seq = canon_tb["sequence_id"].to_numpy()
    rawpos = raw.reset_index().set_index("event_id")
    ts = rawpos.loc[canon_tb["event_id"], "t_seconds"].to_numpy()
    nxt_same = np.r_[seq[1:] == seq[:-1], False]
    zero_gap = int(((np.r_[ts[1:], np.nan] - ts) == 0)[nxt_same].sum())
    neg_gap = int(((np.r_[ts[1:], np.nan] - ts) < 0)[nxt_same].sum())
    el = canon_tb["row_eligible"].to_numpy()
    tid = canon_tb["target_event_id"].to_numpy()
    nxt_id = np.r_[canon_tb["event_id"].to_numpy()[1:], None]
    checks = {
        "cached canonical table equals table rebuilt from raw (all columns, Tier B)": bool(same),
        "event ids unique": bool(canon_tb["event_id"].is_unique),
        "StatsBomb index strictly increasing within each sequence": bool((np.diff(canon_tb["index"].to_numpy())[seq[1:] == seq[:-1]] > 0).all()),
        "every eligible row's target event = next observation of the same sequence": bool((tid[el] == nxt_id[el]).all() and nxt_same[el].all()),
        "no eligible row in period 5": bool(~canon_tb.loc[el, "period"].isin([5]).any()),
        "every eligible row has a usable current 360 snapshot": bool(canon_tb.loc[el, "usable_360"].all()),
        "no target crosses a period or match": bool(nxt_same[el].all()),
        "transitions with equal timestamps (zero gap), all observations": zero_gap,
        "transitions with DECREASING timestamp despite increasing index": neg_gap,
        "eligible rows whose target is not the immediately following raw record (n_skipped_raw_events > 0)":
            int((canon_tb.loc[el, "n_skipped_raw_events"] > 0).sum()),
        "eligible rows: share with skipped raw records": float((canon_tb.loc[el, "n_skipped_raw_events"] > 0).mean()),
        "observations with has_360 but empty freeze frame (not usable)": int((canon_tb["has_360"] & ~canon_tb["usable_360"]).sum()),
        "final-test matches present": int(len(set(canon_tb["match_id"]) & set(part.final_test))),
    }
    # ---- manifest
    man = build_manifest(inp)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    man_path = OUT_DIR / "canonical_evaluation_manifest.parquet"
    man.to_parquet(man_path, index=False)
    man_summary = {"n_rows": len(man), "n_matches": int(man["match_id"].nunique()), "rows_per_fold": man["fold_id"].value_counts().sort_index().to_dict(),
                   "matches_per_fold": man.groupby("fold_id")["match_id"].nunique().to_dict(),
                   "target_class_counts": man["target_class"].value_counts().to_dict(),
                   "event_id_sha256": sha256_array(man["current_event_id"].to_numpy()),
                   "target_sha256": sha256_array(man["target_class_id"].to_numpy()),
                   "fold_of_row_sha256": sha256_array(man["fold_id"].to_numpy()),
                   "window_ids_sha256": sha256_array(inp.rows.ctx), "columns": list(man.columns)}
    out = {"stages": [{"stage": s, "count": c, "note": n} for s, c, n in stages], "decomposition_701144_to_690147": decomposition,
           "checks": checks, "manifest": man_summary}
    (OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out["stages"]).to_csv(OUT_DIR / "tables/row_count_reconciliation.csv", index=False)
    (OUT_DIR / "tables/dataset_reconciliation.json").write_text(json.dumps(out, indent=1, default=int))
    (OUT_DIR / "canonical_evaluation_manifest_summary.json").write_text(json.dumps(man_summary, indent=1, default=int))
    print(json.dumps(out, indent=1, default=int)[:6000])
    P.update(TASK, "completed", note=f"10,997 decomposition: {decomposition}",
             outputs=["tables/row_count_reconciliation.csv", "tables/dataset_reconciliation.json"])
    P.update("B2 canonical evaluation manifest", "completed", note=f"{len(man)} rows",
             outputs=["canonical_evaluation_manifest.parquet", "canonical_evaluation_manifest_summary.json"])


if __name__ == "__main__":
    main()
