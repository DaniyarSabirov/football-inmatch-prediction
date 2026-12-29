"""Experiment 11, item 9: exact cross-validation statistics for every partition used by experiment 11.

Partitions (all match-grouped, development Tier B only):
  outer   the 5 folds: training = 4 folds, validation = 1 fold;
  inner   for each outer fold v, the 4 leave-one-inner-fold-out splits of v's training folds (used for every nested
          selection: F1 decision parameters, F3 smoothing parameters, F4 alpha / eta / T, Markov alpha, MLR C);
  neural  for each outer fold, the MLP / LSTM fit and early-stopping partitions of the training matches
          (10 % of the training matches, common.stopping_matches).
For each partition: matches, rows, class counts and class shares (all 15 classes), and the pairwise match overlaps
(must be 0). Outputs: results/.../audit_data/fold_statistics_full.csv (long), fold_statistics_full.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data"


def main():
    import json
    from src.unified_spatial_experiment9.common import stopping_matches
    man = PR.load_manifest(["match_id", "fold_id", "target_class_id"])
    folds = json.loads((ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/scenarioD15/folds.json").read_text())["scenarioD15"]
    y, mid, fold = man["target_class_id"].to_numpy(), man["match_id"].to_numpy(), man["fold_id"].to_numpy()
    rows = []

    def rec(kind, outer, part, matches, extra=""):
        m = np.isin(mid, list(matches))
        cnt = np.bincount(y[m], minlength=15)
        r = {"partition": kind, "outer_fold": outer, "part": part, "detail": extra, "matches": len(set(matches)), "rows": int(m.sum())}
        for c in range(15):
            r[f"n_{PR.CLASSES[c]}"] = int(cnt[c])
        for c in range(15):
            r[f"share_{PR.CLASSES[c]}"] = cnt[c] / max(1, m.sum())
        rows.append(r)

    checks = []
    for f in folds:
        v = f["fold_id"]
        tr, va = f["train_match_ids"], f["validation_match_ids"]
        rec("outer", v, "training", tr)
        rec("outer", v, "validation", va)
        checks.append(("outer", v, len(set(tr) & set(va))))
        inner = [g for g in folds if g["fold_id"] != v]
        for held in inner:
            itr = [m for g in inner if g is not held for m in g["validation_match_ids"]]
            rec("inner", v, "inner training", itr, f"held = fold {held['fold_id']}")
            rec("inner", v, "inner held-out", held["validation_match_ids"], f"held = fold {held['fold_id']}")
            checks.append((f"inner held {held['fold_id']}", v, len(set(itr) & set(held["validation_match_ids"])) + len(set(itr + held["validation_match_ids"]) & set(va))))
        fit_m, stop_m = stopping_matches(tr, v, 0.10)
        rec("neural", v, "fit", fit_m)
        rec("neural", v, "early stopping", stop_m)
        checks.append(("neural fit/stop", v, len(set(fit_m) & set(stop_m)) + len((set(fit_m) | set(stop_m)) & set(va))))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "fold_statistics_full.csv", index=False)
    md = ["# Exact cross-validation statistics (all partitions used in experiment 11)", "",
          "Rows = canonical evaluation rows (current event with a usable 360 snapshot). Class shares in %. "
          "Full counts for all 15 classes: `fold_statistics_full.csv`.", "",
          "| partition | outer fold | part | detail | matches | rows | Pass | Carry | Pressure | Ball Rec. | other 11 classes |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in D.iterrows():
        other = 100 - 100 * (r["share_Pass"] + r["share_Carry"] + r["share_Pressure"] + r["share_Ball Recovery"])
        md.append(f"| {r.partition} | {r.outer_fold} | {r.part} | {r.detail} | {r.matches} | {r.rows:,} | {100 * r['share_Pass']:.2f} | "
                  f"{100 * r['share_Carry']:.2f} | {100 * r['share_Pressure']:.2f} | {100 * r['share_Ball Recovery']:.2f} | {other:.2f} |")
    md += ["", "**Overlap checks** (all must be 0: train ∩ validation matches; inner train ∩ inner held, and inner sets ∩ outer validation; "
           "fit ∩ stop, and fit/stop ∩ outer validation):", ""]
    md += [f"- {k}, outer fold {v}: {o}" for k, v, o in checks]
    md += ["", f"All overlaps zero: **{all(o == 0 for _, _, o in checks)}**. Smallest class count in any training partition: "
           f"{int(D[D.part.isin(['training', 'inner training', 'fit'])][[f'n_{c}' for c in PR.CLASSES]].min().min())} "
           f"(class {D[D.part.isin(['training', 'inner training', 'fit'])][[f'n_{c}' for c in PR.CLASSES]].min().idxmin()[2:]})."]
    (OUT / "fold_statistics_full.md").write_text("\n".join(md))
    print("\n".join(md[-3:]))


if __name__ == "__main__":
    main()
