"""Derived summary tables of experiment 9 (built ONLY from the evaluated CSVs; no new metric computation):

  tables/spatial_only_comparison.csv          (required table 15)
  tables/feature_group_comparison.csv         (16)  single-group gains Delta_{m,w}(G) per family / window
  tables/per_fold_delta_spatial.csv           (19)  Delta_{m,w} per outer fold
  tables/per_match_summary.csv                (20)  per-match Delta distribution (median, IQR, share improved)
  tables/statistical_tests.csv                (21)  Holm family + experiment-8 re-analysis rows
  tables/historical_vs_canonical_mapping.csv  (27)  unified-benchmark (historical tuning) vs experiment-9 matched protocol
  tables/not_applicable_and_limitations.csv   (28)  every not-applicable cell with its reason + open limitations
  tables/required_tables_index.csv                  index of the 28 required tables -> files
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RES = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
TAB = RES / "tables"
UNI = ROOT / "results/unified_benchmark_audit_2026-12-07/model_comparison.csv"
MAIN = ["XGB", "MLR", "MLP", "LSTM", "RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"]
UNI_NAMES = {"Empirical Frequency": "FREQ", "Markov Chain": "MARKOV", "Multinomial Logistic Regression": "MLR",
             "XGBoost": "XGB", "Multilayer Perceptron": "MLP", "Long Short-Term Memory": "LSTM", "Random Forest": "RF-orig",
             "Naive Bayes": "NB"}


def main():
    mc = pd.read_csv(RES / "model_comparison.csv")
    cp = pd.read_csv(RES / "comparisons.csv")
    get = lambda v, c, m="strict_nll": (mc[(mc.variant == v) & (mc.configuration == c)][m].iloc[0]  # noqa: E731
                                        if len(mc[(mc.variant == v) & (mc.configuration == c)]) else np.nan)
    freq = get("FREQ", "none")
    # 15 spatial-only
    rows = []
    for s in ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS", "S-GEO", "S-GEO+S-VIS"):
        for v in ["XGB", "MLR", "MLP", "FusionHead", "RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"]:
            L = get(v, s)
            rows.append({"configuration": s, "variant": v, "strict_nll": L, "clipped_nll": get(v, s, "clipped_nll"),
                         "accuracy": get(v, s, "accuracy"), "gain_over_FREQ_nats": freq - L if np.isfinite(L) else np.nan})
    for q in ("S-DISC-ZONE", "S-DISC-PRESS", "S-DISC-ZP"):
        L = get("SMARKOV", q)
        rows.append({"configuration": q, "variant": "SMARKOV (conditional frequency)", "strict_nll": L,
                     "clipped_nll": get("SMARKOV", q, "clipped_nll"), "accuracy": get("SMARKOV", q, "accuracy"),
                     "gain_over_FREQ_nats": freq - L})
    pd.DataFrame(rows).to_csv(TAB / "spatial_only_comparison.csv", index=False)
    # 16 single groups
    g = cp[cp.question.str.startswith("single group") | (cp.question == "D_spatial (H_w -> H_w+S-GEO)")
           | (cp.question == "full spatial (H_w -> H_w+S-GEO+S-VIS)")].copy()
    g["variant"] = g.reference.str.split("|").str[0]
    g["window"] = g.reference.str.extract(r"\|H(\d)")[0].astype(int)
    g["added"] = g.comparison.str.split("|").str[1].str.replace(r"^H\d\+", "", regex=True)
    g[["variant", "window", "added", "reference_strict_nll", "comparison_strict_nll", "strict_nll_diff", "strict_nll_ci_low",
       "strict_nll_ci_high", "relative_improvement_pct", "share_matches_improved"]] \
        .sort_values(["variant", "window", "added"]).to_csv(TAB / "feature_group_comparison.csv", index=False)
    # 19 per fold Delta
    bf = pd.read_csv(TAB / "model_comparison_by_fold.csv")
    rows = []
    for v in MAIN:
        for w in (1, 2, 5):
            a = bf[(bf.variant == v) & (bf.configuration == f"H{w}")].set_index("fold")
            b = bf[(bf.variant == v) & (bf.configuration == f"H{w}+S-GEO")].set_index("fold")
            if len(a) == 5 and len(b) == 5:
                for k in range(5):
                    rows.append({"variant": v, "window": w, "fold": k, "strict_nll_H_w": a.strict_nll[k],
                                 "strict_nll_H_w+S-GEO": b.strict_nll[k], "delta_spatial": a.strict_nll[k] - b.strict_nll[k]})
    pf = pd.DataFrame(rows)
    pf.to_csv(TAB / "per_fold_delta_spatial.csv", index=False)
    # 20 per match
    pm = pd.read_csv(TAB / "per_match_nll.csv")
    rows = []
    for v in MAIN:
        for w in (1, 2, 5):
            a = pm[(pm.variant == v) & (pm.configuration == f"H{w}")].set_index("match_id").strict_nll
            b = pm[(pm.variant == v) & (pm.configuration == f"H{w}+S-GEO")].set_index("match_id").strict_nll
            if len(a) and len(b):
                d = (a - b).replace([np.inf, -np.inf], np.nan).dropna()
                rows.append({"variant": v, "window": w, "n_matches_finite": len(d), "median_delta": d.median(),
                             "q25": d.quantile(0.25), "q75": d.quantile(0.75), "min": d.min(), "max": d.max(),
                             "share_matches_improved": float((d > 0).mean())})
    pd.DataFrame(rows).to_csv(TAB / "per_match_summary.csv", index=False)
    # 21 statistical tests
    cp[cp.kind.isin(["holm_family", "experiment8_reanalysis", "adapted", "exploratory"])].to_csv(TAB / "statistical_tests.csv", index=False)
    # 27 historical mapping
    uni = pd.read_csv(UNI)
    rows = []
    for _, r in uni.iterrows():
        v = UNI_NAMES[r.model_family]
        c = "none" if r.feature_configuration == "-" else r.feature_configuration
        e9 = get(v, c)
        rows.append({"family": v, "configuration": c, "unified_benchmark_strict_nll": r.strict_nll,
                     "unified_benchmark_clipped_nll": r.clipped_nll, "unified_provenance": r.provenance,
                     "experiment9_strict_nll": e9, "experiment9_clipped_nll": get(v, c, "clipped_nll"),
                     "experiment9_source": (mc[(mc.variant == v) & (mc.configuration == c)].source.iloc[0]
                                            if np.isfinite(e9) or len(mc[(mc.variant == v) & (mc.configuration == c)]) else "pending"),
                     "difference_exp9_minus_unified": e9 - r.strict_nll if np.isfinite(e9) and np.isfinite(r.strict_nll) else np.nan,
                     "note": "identical artefact" if v in ("FREQ", "MARKOV", "NB") else
                             "matched experiment-9 protocol (reduced tuning) vs historical tuning; same rows"})
    pd.DataFrame(rows).to_csv(TAB / "historical_vs_canonical_mapping.csv", index=False)
    # 28 not applicable + limitations
    cov = pd.read_csv(TAB / "coverage_matrix_final.csv")
    na = cov[~cov.applicable][["variant", "feature_configuration", "matrix", "reason_not_applicable"]].assign(kind="not applicable")
    open_ = cov[cov.applicable & (cov.status != "completed") & ~cov.status.astype(str).str.startswith("reused")][
        ["variant", "feature_configuration", "matrix", "status"]].rename(columns={"status": "reason_not_applicable"}) \
        .assign(kind="applicable but not completed")
    pd.concat([open_, na]).to_csv(TAB / "not_applicable_and_limitations.csv", index=False)
    # training time summary
    tt = pd.read_csv(TAB / "training_time.csv")
    if len(tt):
        tt.groupby(["variant", "source"]).seconds.agg(["count", "sum", "mean", "max"]).reset_index() \
            .rename(columns={"count": "n_folds", "sum": "total_seconds", "mean": "mean_seconds_per_fold", "max": "max_seconds"}) \
            .to_csv(TAB / "training_time_summary.csv", index=False)
    # index
    idx = [(1, "Model-family inventory", "tables/model_family_inventory.csv"),
           (2, "Model-variant inventory", "tables/model_variant_inventory.csv"),
           (3, "Feature registry", "spatial_feature_registry_exp9.csv; tables/feature_configuration_registry.csv"),
           (4, "Model-feature compatibility matrix", "tables/model_feature_compatibility.csv"),
           (5, "Experiment coverage matrix", "tables/coverage_matrix_final.csv; tables/coverage_matrix_final_wide.csv"),
           (6, "Unified strict log loss", "tables/unified_strict_nll_wide.csv"),
           (7, "Unified clipped log loss", "tables/unified_clipped_nll_wide.csv"),
           (8, "Unified Brier score", "tables/unified_brier_wide.csv"),
           (9, "Unified accuracy", "tables/unified_accuracy_wide.csv"),
           (10, "Unified macro-F1", "tables/unified_macro_f1_wide.csv"),
           (11, "Unified weighted-F1", "tables/unified_weighted_f1_wide.csv"),
           (12, "Unified Shot AP", "tables/unified_shot_ap_wide.csv"),
           (13, "Per-class metrics", "per_class_metrics.csv"),
           (14, "History-only vs spatial improvement", "spatial_improvements.csv"),
           (15, "Spatial-only comparison", "tables/spatial_only_comparison.csv"),
           (16, "Feature-group comparison", "tables/feature_group_comparison.csv"),
           (17, "Leave-one-group-out ablation", "exploratory_logo.csv"),
           (18, "Calibration comparison", "calibration_results.csv; tables/calibration_bins.csv"),
           (19, "Per-fold results", "tables/model_comparison_by_fold.csv; tables/per_fold_delta_spatial.csv"),
           (20, "Per-match results", "tables/per_match_nll.csv; tables/per_match_summary.csv"),
           (21, "Confidence intervals and tests", "comparisons.csv; tables/statistical_tests.csv"),
           (22, "Hyperparameter selection", "tables/hyperparameter_selection.csv; tables/neural_tuning_sensitivity.csv"),
           (23, "Solver convergence diagnostics", "tables/convergence_diagnostics.csv"),
           (24, "RF zero-probability diagnostics", "tables/rf_zero_probability_diagnostics.csv"),
           (25, "Training time and resources", "tables/training_time.csv; tables/training_time_summary.csv"),
           (26, "Artifact reuse and compatibility", "tables/artifact_reuse_compatibility.csv; tables/reuse_verification.json"),
           (27, "Historical vs canonical mapping", "tables/historical_vs_canonical_mapping.csv"),
           (28, "Limitations and not-applicable configurations", "tables/not_applicable_and_limitations.csv; limitations.md")]
    ix = pd.DataFrame(idx, columns=["number", "table", "files"])
    ix["all_files_exist"] = ix.files.map(lambda s: all((RES / f.strip()).exists() for f in s.split(";")))
    ix.to_csv(TAB / "required_tables_index.csv", index=False)
    print(ix.to_string())


if __name__ == "__main__":
    main()
