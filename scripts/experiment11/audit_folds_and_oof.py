"""Experiment 11, Audit B (part 2): folds, fold statistics, final-test isolation and OOF-prediction coverage.

Reads only development-side metadata (split manifest id lists, folds.json, the canonical evaluation manifest) and
the saved OOF prediction artefacts. Writes into results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/:
  fold_statistics.csv            per fold: train / validation matches and rows, intersections
  fold_class_counts.csv          per fold x class: validation and training counts and frequencies
  fold_reproduction.json         StratifiedGroupKFold re-run of the documented fold rule (experiment 2 rows)
  oof_cell_inventory.csv         every saved OOF cell: provenance, coverage, validity, strict / clipped log loss,
                                 exact zeros, and the value reported earlier (master results table)
  audit_folds_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data"


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    s = json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())
    final, dev, pilot = set(s["final_test_match_ids"]), set(s["development_match_ids"]), set(s["pilot_match_ids"])
    tier_b = dev - pilot
    folds = json.loads((ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/scenarioD15/folds.json").read_text())["scenarioD15"]
    man = PR.load_manifest()
    summ: dict = {"n_final_test_ids": len(final), "n_development": len(dev), "n_pilot": len(pilot),
                  "n_tier_b": len(tier_b), "final_test_in_development": len(final & dev),
                  "final_test_in_manifest": int(man["match_id"].isin(final).sum()),
                  "manifest_matches": int(man["match_id"].nunique()),
                  "manifest_matches_equal_tier_b": set(man["match_id"].unique()) == tier_b,
                  "pilot_in_manifest": int(man["match_id"].isin(pilot).sum())}

    # ------------------------------------------------------------------ folds
    vals = [set(f["validation_match_ids"]) for f in folds]
    summ["validation_sets_pairwise_disjoint"] = all(not (vals[i] & vals[j]) for i in range(5) for j in range(i + 1, 5))
    summ["validation_union_equals_tier_b"] = set().union(*vals) == tier_b
    rows, ccount = [], []
    y = man["target_class_id"].to_numpy()
    for f in folds:
        k = f["fold_id"]
        tr, va = set(f["train_match_ids"]), set(f["validation_match_ids"])
        mv = man["fold_id"].to_numpy() == k
        rows.append({"fold": k, "train_matches": len(tr), "validation_matches": len(va),
                     "train_validation_match_intersection": len(tr & va),
                     "train_union_validation_equals_tier_b": (tr | va) == tier_b,
                     "manifest_validation_matches_equal_folds_json": set(man.loc[mv, "match_id"].unique()) == va,
                     "train_rows": int((~mv).sum()), "validation_rows": int(mv.sum()),
                     "validation_row_share": float(mv.mean()),
                     "final_test_in_train": len(tr & final), "final_test_in_validation": len(va & final)})
        for c in range(PR.K):
            nv, nt = int((y[mv] == c).sum()), int((y[~mv] == c).sum())
            ccount.append({"fold": k, "class_id": c, "class": PR.CLASSES[c], "validation_count": nv,
                           "validation_freq": nv / mv.sum(), "train_count": nt, "train_freq": nt / (~mv).sum()})
    fs = pd.DataFrame(rows)
    fs.loc[len(fs)] = {"fold": "total", "train_matches": np.nan, "validation_matches": fs["validation_matches"].sum(),
                       "train_rows": np.nan, "validation_rows": fs["validation_rows"].sum()}
    fs.to_csv(OUT / "fold_statistics.csv", index=False)
    cc = pd.DataFrame(ccount)
    cc.to_csv(OUT / "fold_class_counts.csv", index=False)
    vf = cc.pivot(index="class", columns="fold", values="validation_freq")
    summ["max_abs_fold_class_freq_deviation_from_pooled"] = float(
        (vf.sub(pd.Series(np.bincount(y, minlength=PR.K) / len(y), index=PR.CLASSES).reindex(vf.index), axis=0)).abs().max().max())

    # ------------------------------------------------------------------ fold-rule reproduction
    # Folds were built from the experiment-2 Tier B FILTERED8 evaluation rows with filtered8 class ids
    # (scripts/run_markov_hmm_cost_sensitive_v2.py:130-133, splits.grouped_folds); folds.json is stored under
    # scenarioD15/ but is the shared partition. A first attempt on scenarioD15 rows reproduced 0/5 folds.
    from sklearn.model_selection import StratifiedGroupKFold
    f8_order = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed"]
    p2 = pd.read_parquet(ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/filtered8/predictions_filtered8.parquet",
                         columns=["match_id", "true_next_event"])
    tid = p2["true_next_event"].map({c: i for i, c in enumerate(f8_order)}).to_numpy()
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261027)
    got = [set(p2["match_id"].to_numpy()[vi]) for _, vi in sgk.split(np.zeros(len(p2)), tid, p2["match_id"].to_numpy())]
    rep = {"rule": "StratifiedGroupKFold(5, shuffle=True, random_state=20261027) over experiment-2 Tier B filtered8 "
                   "evaluation rows (stored order), y = filtered8 class id, groups = match_id",
           "n_rows": len(p2),
           "matched_folds": [bool(got[f["fold_id"]] == set(f["validation_match_ids"])) for f in folds],
           "note_first_attempt": "scenarioD15 rows: 0/5 folds reproduced (wrong row set, as the code shows)"}
    rep["reproduced_exactly"] = all(rep["matched_folds"])
    (OUT / "fold_reproduction.json").write_text(json.dumps(rep, indent=1, default=str))

    # ------------------------------------------------------------------ OOF cells
    mres = pd.read_csv(ROOT / "reports/comprehensive_results_2026_12_16/master_results_all_models_all_variants.csv")
    mres = mres[mres["n_rows"] == PR.N_ROWS]
    inv = []
    for cell in PR.discover():
        rec = {"source": cell.source, "family": cell.family, "config": cell.config, "path": str(cell.path.relative_to(ROOT))}
        try:
            P, info = PR.load(cell, man, verify_sha=True)
        except PR.AlignmentError as exc:
            rec.update(status="FAIL", error=str(exc))
            inv.append(rec)
            print("FAIL", cell.key, exc, flush=True)
            continue
        pt = P[np.arange(len(y)), y]
        with np.errstate(divide="ignore"):
            strict = float(-np.log(pt).mean())
        clipped = float(-np.log(np.clip(pt, 1e-15, 1)).mean())
        rec.update(status="OK", coverage_exact=True, max_row_sum_dev=info["max_row_sum_deviation"],
                   n_exact_zero_entries=info["n_exact_zero_entries"], n_true_class_zero=int((pt == 0).sum()),
                   strict_nll=strict, clipped_nll_1e15=clipped, accuracy=float((P.argmax(1) == y).mean()),
                   train_plus_val_equals_total=info.get("train_plus_val_equals_total"))
        inv.append(rec)
        print("OK  ", cell.source, cell.key, round(strict, 6), flush=True)
    inv = pd.DataFrame(inv)
    # earlier reported strict values (any record with the same strict NLL to 1e-6 is a reproduction match)
    rep_vals = mres["strict_nll"].to_numpy(dtype=float)

    def matched(v):
        if not np.isfinite(v):
            return bool(np.isinf(rep_vals).any())
        return bool((np.abs(rep_vals - v) < 1e-6).any())
    inv["strict_matches_a_reported_value"] = [matched(v) if s == "OK" else False for v, s in zip(inv.get("strict_nll", np.nan), inv["status"])]
    inv.to_csv(OUT / "oof_cell_inventory.csv", index=False)
    summ["oof_cells_total"] = len(inv)
    summ["oof_cells_ok"] = int((inv["status"] == "OK").sum())
    summ["oof_cells_fail"] = int((inv["status"] != "OK").sum())
    summ["oof_cells_with_finite_strict_matching_report"] = int(inv["strict_matches_a_reported_value"].sum())
    summ["seconds"] = round(time.time() - t0, 1)
    (OUT / "audit_folds_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))
    print(fs.to_string())
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
