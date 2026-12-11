# Progress — unified benchmark audit

Last update: 2026-12-08T07:02:55+01:00. Generated from `progress.json` (do not edit by hand).

## Completed (28)

| Task | Phase | Started | Finished | Outputs | Notes |
|---|---|---|---|---|---|
| A0 caffeinate keep-awake (PID 8277) | A | 2026-12-07T20:57:29+01:00 | 2026-12-08T07:02:55+01:00 |  | own caffeinate PID 8277 terminated at the end of the assignment (2026-12-08); no other process touched |
| A1 pre-audit test suite | A |  | 2026-12-07T20:57:29+01:00 | `results/unified_benchmark_audit_2026-12-07/pre_audit/test_results_pre_audit.txt` | 708 passed in 380.60 s (previous session, 18:30) |
| A2 pre-audit repository snapshot | A | 2026-12-07T20:57:29+01:00 | 2026-12-07T20:57:33+01:00 |  | pre_audit/repository_snapshot_pre_audit.json |
| B1 dataset / row-count reconciliation | B | 2026-12-07T21:07:00+01:00 | 2026-12-07T21:07:41+01:00 | `tables/row_count_reconciliation.csv`<br>`tables/dataset_reconciliation.json` | 10,997 decomposition: {'scenarioD15_eval_rows': 701144, 'actions15_eval_rows': 690147, 'difference': 10997, 'rows_lost_because_current_event_is_a_companion': 10916, 'rows_lost_by_rule': {'K2': 9397, 'K1': 973, 'K3': 546}, 'rows_lost_for_another_reason': 81, 'of_which_current_event_becomes_last_of_period_after_removal': 81, 'rows_gained': 0, 'rows_in_both': 690147, 'rows_in_both_with_changed_target_event': 15538, 'rows_in_both_with_changed_target_class': 15491} |
| B2 canonical evaluation manifest | B |  | 2026-12-07T21:07:41+01:00 | `canonical_evaluation_manifest.parquet`<br>`canonical_evaluation_manifest_summary.json` | 690147 rows |
| B3 feature registry + old-to-new naming | B |  | 2026-12-07T21:25:56+01:00 |  | registry.py; feature_definitions.md; feature_naming_mapping.csv (22 rows) |
| B4 feature-equivalence verification (re-prediction from stored models) | B | 2026-12-07T21:12:24+01:00 | 2026-12-07T21:13:21+01:00 | `tables/feature_equivalence_verification.csv` | 18/18 checks passed |
| B5 metric implementation audit | B | 2026-12-07T21:52:05+01:00 | 2026-12-08T06:45:27+01:00 |  | evaluator verified (hand examples, sklearn, 77/77 historical); logistic investigation complete (tables/logistic_regression_investigation.json) |
| B6 Markov vs MLR row-level comparison | B | 2026-12-07T21:52:58+01:00 | 2026-12-08T06:45:27+01:00 |  | full data: dLL 2.45e-6, argmax agreement 100 %, max dp 0.0026 (logistic_regression_investigation.md) |
| C1 centralized evaluator + reference implementation | C |  | 2026-12-08T06:45:27+01:00 |  | src/unified_benchmark/evaluation.py; evaluate_all.py run on 61 configurations, 0 missing |
| D1 synthetic / numerical tests | D |  | 2026-12-08T06:45:27+01:00 |  | tests/test_unified_benchmark_{evaluation,models,rf_remedies}.py: 15+9+4 |
| E1 count models: frequency, Markov H1/H2/H5 | E | 2026-12-07T21:11:36+01:00 | 2026-12-08T01:05:48+01:00 | `data/interim/unified_benchmark_audit/predictions/FREQ_H1.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MARKOV_H1.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MARKOV_H2.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MARKOV_H5.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MARKOVHIST_H2.parquet` | all configurations written |
| E2 Naive Bayes H1/H2/H5 | E | 2026-12-07T21:14:27+01:00 | 2026-12-08T01:05:48+01:00 | `data/interim/unified_benchmark_audit/predictions/NB_H1.parquet`<br>`data/interim/unified_benchmark_audit/predictions/NB_H2.parquet`<br>`data/interim/unified_benchmark_audit/predictions/NB_H5.parquet` | all configurations written |
| E3 MLR H1/H2/H5 (unified) | E | 2026-12-07T21:16:08+01:00 | 2026-12-08T01:06:50+01:00 | `data/interim/unified_benchmark_audit/predictions/MLR_H1.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MLR_H2.parquet`<br>`data/interim/unified_benchmark_audit/predictions/MLR_H5.parquet` | MLR-H5 done (13,565 s, full grid); C per fold 10,1,1,1,10 = experiment 6A choices |
| E4 MLP H1/H2 | E | 2026-12-07T21:02:28+01:00 | 2026-12-08T02:28:42+01:00 | `data/interim/unified_benchmark_audit/training/MLP_H1`<br>`data/interim/unified_benchmark_audit/training/MLP_H2` | 10/10 folds |
| E5 LSTM H1/H2 | E | 2026-12-07T21:02:28+01:00 | 2026-12-08T02:28:42+01:00 | `data/interim/unified_benchmark_audit/training/LSTM_H1`<br>`data/interim/unified_benchmark_audit/training/LSTM_H2` | 10/10 folds |
| E6 RF H1/H2 | E | 2026-12-07T21:02:28+01:00 | 2026-12-08T02:28:42+01:00 | `data/interim/unified_benchmark_audit/training/RF_H1`<br>`data/interim/unified_benchmark_audit/training/RF_H2` | 10/10 folds; supervisor exited 02:28, 0 failures |
| E7 RF zero-probability remedies | E | 2026-12-07T21:14:57+01:00 | 2026-12-08T05:47:22+01:00 |  | H1/H2/H5 remedies + diagnostic re-selection (rf_reselect.py): RF H5 re-selected 1.05268 vs primary +inf; tables/rf_reselection.csv |
| F1 unified evaluation of all stored OOF predictions | F | 2026-12-07T21:31:30+01:00 | 2026-12-08T05:50:32+01:00 | `model_comparison.csv`<br>`model_comparison_by_fold.csv`<br>`per_class_metrics.csv`<br>`historical_vs_corrected_results.csv`<br>`tables/all_configurations_metrics.csv`<br>`tables/strict_vs_clipped_log_loss.csv` | 61 configurations evaluated; missing: []; 173s |
| G1 match-level bootstrap / paired comparisons | G | 2026-12-07T21:37:17+01:00 | 2026-12-08T05:50:32+01:00 | `statistical_comparison.csv`<br>`tables/per_match_paired_nll.csv`<br>`tables/seed_robustness.csv` | 504 comparison rows |
| H1 documentation (markdown deliverables) | H | 2026-12-07T21:40:54+01:00 | 2026-12-08T07:02:19+01:00 |  | all markdown deliverables written; RF audit corrected (defect 9); executive_summary, audit_report, study guide 0-9 complete |
| H2 figures | H | 2026-12-07T21:40:54+01:00 | 2026-12-08T06:45:27+01:00 |  | 7 figures regenerated on final results and visually inspected 2026-12-08 (fig1 labels, fig4 legend, fig6 limits, fig7 ticks fixed) |
| H3 professor PDF + LaTeX | H | 2026-12-08T06:45:27+01:00 | 2026-12-08T07:02:19+01:00 |  | report/main.pdf 17 pages, 0 overfull boxes, no placeholders; rendered pages inspected |
| H4 student study guide + demo CLI | H |  | 2026-12-08T07:02:19+01:00 |  | study_guide.md sections 0-9; demo_example_output.txt (match metadata added to demo) |
| I1 second independent audit | I | 2026-12-07T23:14:27+01:00 | 2026-12-08T07:02:19+01:00 | `results/unified_benchmark_audit_2026-12-07/audit/independent_audit.csv` | 457 checks, 0 failed (after fixing 2 over-strict audit checks, defects 10-11) |
| I2 final test suite | I |  | 2026-12-08T07:02:19+01:00 | `results/unified_benchmark_audit_2026-12-07/test_results.txt` | 736 passed, 0 failed (416 s) |
| I3 post-audit snapshot / integrity | I |  | 2026-12-08T07:02:19+01:00 | `results/unified_benchmark_audit_2026-12-07/post_audit/repository_snapshot_post_audit.json` | historical results, data, raw, pre-existing configs unchanged; HEAD ec6785b; 0 tracked modifications; nothing committed or pushed |
| supervisor | E |  | 2026-12-08T02:28:10+01:00 |  | all jobs finished; failed 0 |

## Event log (latest 40)

- 2026-12-08T02:26:40+01:00 — E4 MLP H1/H2: completed 10/10 folds complete
- 2026-12-08T02:26:40+01:00 — E5 LSTM H1/H2: completed 10/10 folds complete
- 2026-12-08T02:26:40+01:00 — E6 RF H1/H2: running 9/10 folds complete; running: RF-H1 fold 4
- 2026-12-08T02:27:10+01:00 — E4 MLP H1/H2: completed 10/10 folds complete
- 2026-12-08T02:27:10+01:00 — E5 LSTM H1/H2: completed 10/10 folds complete
- 2026-12-08T02:27:10+01:00 — E6 RF H1/H2: running 9/10 folds complete; running: RF-H1 fold 4
- 2026-12-08T02:27:40+01:00 — E4 MLP H1/H2: completed 10/10 folds complete
- 2026-12-08T02:27:40+01:00 — E5 LSTM H1/H2: completed 10/10 folds complete
- 2026-12-08T02:27:40+01:00 — E6 RF H1/H2: running 9/10 folds complete; running: RF-H1 fold 4
- 2026-12-08T02:28:10+01:00 — E4 MLP H1/H2: completed 10/10 folds complete
- 2026-12-08T02:28:10+01:00 — E5 LSTM H1/H2: completed 10/10 folds complete
- 2026-12-08T02:28:10+01:00 — E6 RF H1/H2: completed 10/10 folds complete
- 2026-12-08T02:28:10+01:00 — supervisor: completed all jobs finished; failed 0
- 2026-12-08T02:28:42+01:00 — E4 MLP H1/H2: completed 10/10 folds
- 2026-12-08T02:28:42+01:00 — E5 LSTM H1/H2: completed 10/10 folds
- 2026-12-08T02:28:42+01:00 — E6 RF H1/H2: completed 10/10 folds; supervisor exited 02:28, 0 failures
- 2026-12-08T02:28:45+01:00 — E7 RF zero-probability remedies: running H1/H2 started 02:30 (continuation: rerun the same command; finished folds are skipped)
- 2026-12-08T02:28:52+01:00 — E7 RF zero-probability remedies: running features ['H1', 'H2']
- 2026-12-08T02:31:47+01:00 — E7 RF zero-probability remedies: running H1 complete
- 2026-12-08T02:37:07+01:00 — E7 RF zero-probability remedies: running H2 complete
- 2026-12-08T05:47:22+01:00 — E7 RF zero-probability remedies: completed H1/H2/H5 remedies + diagnostic re-selection (rf_reselect.py): RF H5 re-selected 1.05268 vs primary +inf; tables/rf_reselection.csv
- 2026-12-08T05:47:23+01:00 — F1 unified evaluation of all stored OOF predictions: running full run started; next: calibration_summary, collect_tables, make_figures, latex_tables
- 2026-12-08T05:47:39+01:00 — F1 unified evaluation of all stored OOF predictions: running 
- 2026-12-08T05:50:30+01:00 — G1 match-level bootstrap / paired comparisons: running 
- 2026-12-08T05:50:32+01:00 — F1 unified evaluation of all stored OOF predictions: completed 61 configurations evaluated; missing: []; 173s
- 2026-12-08T05:50:32+01:00 — G1 match-level bootstrap / paired comparisons: completed 504 comparison rows
- 2026-12-08T06:45:27+01:00 — B5 metric implementation audit: completed evaluator verified (hand examples, sklearn, 77/77 historical); logistic investigation complete (tables/logistic_regression_investigation.json)
- 2026-12-08T06:45:27+01:00 — B6 Markov vs MLR row-level comparison: completed full data: dLL 2.45e-6, argmax agreement 100 %, max dp 0.0026 (logistic_regression_investigation.md)
- 2026-12-08T06:45:27+01:00 — C1 centralized evaluator + reference implementation: completed src/unified_benchmark/evaluation.py; evaluate_all.py run on 61 configurations, 0 missing
- 2026-12-08T06:45:27+01:00 — D1 synthetic / numerical tests: completed tests/test_unified_benchmark_{evaluation,models,rf_remedies}.py: 15+9+4
- 2026-12-08T06:45:27+01:00 — H2 figures: completed 7 figures regenerated on final results and visually inspected 2026-12-08 (fig1 labels, fig4 legend, fig6 limits, fig7 ticks fixed)
- 2026-12-08T06:45:27+01:00 — H1 documentation (markdown deliverables): running RF audit corrected (re-selection finding, §6-7); executive_summary/audit_report in progress
- 2026-12-08T06:45:27+01:00 — H3 professor PDF + LaTeX: running rf.tex corrected; remaining generated/*.tex placeholders being written
- 2026-12-08T07:02:19+01:00 — H1 documentation (markdown deliverables): completed all markdown deliverables written; RF audit corrected (defect 9); executive_summary, audit_report, study guide 0-9 complete
- 2026-12-08T07:02:19+01:00 — H3 professor PDF + LaTeX: completed report/main.pdf 17 pages, 0 overfull boxes, no placeholders; rendered pages inspected
- 2026-12-08T07:02:19+01:00 — H4 student study guide + demo CLI: completed study_guide.md sections 0-9; demo_example_output.txt (match metadata added to demo)
- 2026-12-08T07:02:19+01:00 — I1 second independent audit: completed 457 checks, 0 failed (after fixing 2 over-strict audit checks, defects 10-11)
- 2026-12-08T07:02:19+01:00 — I2 final test suite: completed 736 passed, 0 failed (416 s)
- 2026-12-08T07:02:19+01:00 — I3 post-audit snapshot / integrity: completed historical results, data, raw, pre-existing configs unchanged; HEAD ec6785b; 0 tracked modifications; nothing committed or pushed
- 2026-12-08T07:02:55+01:00 — A0 caffeinate keep-awake (PID 8277): completed own caffeinate PID 8277 terminated at the end of the assignment (2026-12-08); no other process touched
