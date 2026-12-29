# Experiment 11 — independent scientific audit, model-behaviour analysis and class-imbalance investigation

**Date:** 2026-12-28. **Task:** `actions15_360current_v1` (unchanged). **Branch:**
`experiments/experiment11-imbalance-analysis` (developed locally on `experiments/exp11-audit-behaviour-imbalance`).

**Status (2026-12-29):** Stages 1–5 are complete. The Stage 6 checkpoint was approved. Phase 2 (F1–F5, F8, errata) is
**complete**: start with [`PHASE2_SUMMARY.md`](PHASE2_SUMMARY.md), then
[`DECISION_REPORT_stage6.md`](DECISION_REPORT_stage6.md) for the Stage 1–5 evidence.

**Constraints honoured.**
- The final test was never loaded.
- Historical experiments are unchanged.
- No result was overwritten.
- No full-scale experiment was launched.

## Deliverables (prompt §16)

| # | Deliverable | File(s) | Status |
|---|---|---|---|
| 1 | Independent mathematical audit | `audit_math/math_audit_report.md`; code reconstructions `audit_math/reconstruction_*.md`; `audit_math/documentation_consistency.md`; `audit_math/loss_functions_and_objectives.md` | complete |
| 2 | Dataset and cross-validation audit | `audit_data/dataset_cv_audit_report.md` (+ `rebuild_checks.json`, `feature_audit.json`, `fold_reproduction.json`) | complete |
| 3 | Exact fold statistics | `audit_data/fold_statistics.csv`, `audit_data/fold_class_counts.csv` | complete |
| 4 | Experimental coverage matrix | `coverage/coverage_matrix.md` / `.csv` | complete |
| 5 | Missing-result investigation | `coverage/missing_results_investigation.md` | complete (RF × T proposed) |
| 6 | Actual vs predicted class distributions | `behaviour/behaviour_report.md` §1; `behaviour/all_cells_per_class.csv` | complete (all 410 cells) |
| 7 | Per-class performance | `behaviour/behaviour_report.md` §2; `behaviour/all_cells_per_class.csv` | complete |
| 8 | Confusion matrices and transition analysis | `behaviour/focus_confusion.csv`, `behaviour/empirical_transitions.csv`, `behaviour/focus_transition_*.csv`, `behaviour/focus_performance_by_current.csv`, `behaviour/baselines.csv` | complete |
| 9 | Observation-level error analysis | `behaviour/observation_examples.md` / `.csv` | complete |
| 10 | Root-cause hypothesis assessment | `hypotheses/root_cause_assessment.md` | complete |
| 11 | H1 vs additional information | `hypotheses/information_and_overfitting_report.md` §1–2; `hypotheses/information_comparisons.csv` | complete |
| 12 | Current-event dependency and feature ablation | same report §3; `pilot/pilot_proxy.csv` | complete (MLP; exploratory) |
| 13 | Regularisation and overfitting | same report §4; `hypotheses/generalization_gap.csv`, `hypotheses/regularization_sensitivity.csv`, `pilot/pilot_learning_curve.csv` | complete |
| 14 | Imbalance-method comparison | `pilot/pilot_report.md` §2 | complete |
| 15 | Preliminary pilot results | `pilot/pilot_report.md` §3–5; `pilot/pilot_*.csv`; `behaviour/posthoc_*.csv` | complete |
| 16 | Revised unified tables | `tables/revised_tables.md`, `tables/table_[A-D]_*.csv` | complete (verified available results; no bold) |
| 17 | Prioritised full experimental proposal | `DECISION_REPORT_stage6.md` §14–16 | awaiting approval |
| 18 | Test and reproducibility report | `test_and_reproducibility.md` | complete |
| 19 | Independent re-audit after approved full experiments | `F8_reaudit_report.md` | complete: PASS WITH LIMITATIONS; text corrections applied |
| — | Phase 2: F1 decision layer, F2 RF ×T, F3 Markov smoothing, F4 NB ablation, F5 seeds, item 8 calibration, item 9 fold statistics, errata | `f1_decision/`, `phase2/`, `calibration/`, `audit_data/fold_statistics_full.md`, `errata_recompute/`, `docs/errata_2026-12-28.md`, `F6_F7_not_executed.md` | complete |
| — | Consolidation: X3 float64 storage fix, NB-joint, inner-fit reproduction, evaluation v2, comprehensive report v2.0, final verification | `phase2_v2/`, `decision_log.md` #26–#32, `reports/comprehensive_results_2026_12_29/` | complete |

Deviations and corrections: [`decision_log.md`](decision_log.md).

**Later work.** Follow-up and supervisor summary: `results/experiment11_followup_2026-12-29/`. Current report: version 2.1 in
`reports/comprehensive_results_2026_12_29/` (v2.0 is kept). Run logs (`logs/`) are local and not published.

## Code

Stages 1–5 modified no existing file. The approved errata phase changed `src/unified_benchmark/evaluation.py` and
`scripts/unified_benchmark/evaluate_all.py` (E1), two description strings and two current standards (`docs/errata_2026-12-28.md` §3).
The table lists the Stage 1–5 code; phase 2 and follow-up scripts are in the same directories.

| Path | Purpose |
|---|---|
| `src/experiment11/predictions.py` | independent loader and verifier of every OOF artefact |
| `src/experiment11/metrics.py` | independent metric implementation (strict/clipped NLL, Brier decompositions, P/R/F1, AP, ECE, confidence profile) |
| `src/experiment11/bootstrap.py` | paired match-level bootstrap |
| `src/experiment11/pilot_neural.py` | MLP training variants (weighted CE, focal loss), bitwise-equal to exp 9 when unweighted |
| `scripts/experiment11/audit_dataset_rebuild.py`, `audit_folds_and_oof.py`, `audit_features.py` | Audit B |
| `scripts/experiment11/behaviour_analysis.py`, `observation_examples.py`, `posthoc_decisions.py` | Task A / H6 |
| `scripts/experiment11/information_comparisons.py`, `generalization_gap.py` | Task C |
| `scripts/experiment11/run_pilot_mlp.py`, `run_pilot_xgb.py`, `run_stmarkov.py`, `run_pilot_lanes.sh`, `evaluate_pilot.py` | pilot |
| `scripts/experiment11/build_coverage_and_tables.py` | Task E, Tables A–D |
| `configs/experiment11_pilot_v1.yaml` | pilot registration (written before any run) |
| `tests/test_experiment11_metrics.py`, `tests/test_experiment11_model_math.py` | 14 reference tests |

**Artefacts.** Pilot checkpoints are in `data/interim/experiment11/pilot/` (git-ignored; 2.4 GB).
