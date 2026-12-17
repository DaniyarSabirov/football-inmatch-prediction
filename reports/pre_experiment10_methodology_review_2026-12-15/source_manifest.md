# Source manifest

This lists the repository evidence for every important conclusion. All paths are relative to the repository root. Nothing listed here was modified.

## Generated in this review (new files only)

| File | Content | How produced |
|---|---|---|
| `scripts/temporal_data_audit.py` | read-only timestamp audit | written for this review |
| `audit_outputs/temporal_audit_results.json` | all audit numbers | `.venv/bin/python …/scripts/temporal_data_audit.py` (4.1 s) |
| `audit_outputs/gap_by_previous_current_class_pair_top40.csv` | gap by class pair | same run |
| `audit_outputs/gap_prev_by_current_class.csv` | gap by current class | same run |
| `audit_outputs/manual_example_sequence_excerpt.csv` | manual example | same run |
| `scripts/runtime_estimation.py` → `audit_outputs/runtime_estimates.json` | runtime medians and plan totals | `.venv/bin/python …/scripts/runtime_estimation.py` |

**Ad-hoc read-only checks.** These were run as one-line commands; the results are quoted in the documents.
- `minute == offset(period) + floor(τ/60)` and `second == floor(τ mod 60)`: share 1.0 on the development raw table.
- Raw records of match 3764440, indices 1–22: the skipped records are Ball Receipt*.
- The MLR H1+S-GEO+S-VIS per-fold times: 504, 509, 508, 26,906 and 587 s.
- Exp 9 `model_comparison.csv`: zero-probability counts by variant.
- Existence of the stored OOF baselines: `data/interim/spatial_features_experiment8/checkpoints/primary/{MLR,XGB}/{H1,H2,H5,H1_S-GEO,H2_S-GEO,H5_S-GEO}/fold*/proba.npy` and `data/interim/unified_spatial_experiment9/checkpoints/primary/{MLP,LSTM}/…`.
- `df -h`: 18 GiB free.

## Evidence by conclusion

| Conclusion | Evidence |
|---|---|
| Issue A (order) wrong in the report; correct convention elsewhere | progress report `.tex` l.462, l.817; `docs/thesis/05_xgboost_gradient_boosting.md` l.64; `docs/thesis/06_…` l.1, l.53; `docs/thesis/07_…` l.385; `results/unified_benchmark_audit_2026-12-07/feature_definitions.md` l.94; `limitations.md` l.34; `executive_summary.md` l.48 |
| Issue B | report l.585–586; `results/unified_spatial_benchmark_experiment9_2026-12-09/model_comparison.csv` columns `n_zero_entries`, `n_true_class_zero`, `min_positive_probability` (XGB 0 zeros, min 2.95e-8; HNB-gauss 18,021 zero entries, 55 true-class zeros) |
| Issue C | report l.725–726, l.813; derivation in the review PDF §2 |
| Issue D | report l.99–101, l.971–972; Exp 9 `limitations.md` l.43; no isolating experiment found in Exp 9 / unified audit docs (grep "conditional independ", "correlat") |
| Issue E | report l.106, l.395, l.1202 |
| Issue F | report l.1022 |
| Protocol prediction moment and forbidden fields | `docs/canonical_prediction_protocol.md` §5 (l.125–145); `src/sequence_models/canonical_task.py` l.48–53 (`FORBIDDEN_RAW_FIELDS`) |
| Canonical counts | `data/interim/canonical_task/actions15_360current_v1/manifest.json` (782,377 / 781,735 / 690,147; 52,956 targets without 360) |
| Timestamp parsing | `src/sequence_models/raw_events.py` l.53–56, l.91–94 |
| Development-only raw cache | `configs/actions15_360current_v1.yaml` l.34; `src/sequence_models/experiment_v2.py` l.96–103 |
| Temporal dimension empty in Exp 9 | `src/unified_spatial_experiment9/registry.py` l.9, 46, 190–191 |
| S-GEO is the confirmatory set; S-GEO+S-VIS a complete set | `results/unified_spatial_benchmark_experiment9_2026-12-09/registered_config_v1.yaml` l.21, l.106 |
| MLR C = 10 fixed; XGB θ_A with inner-CV rounds | same file l.39–40 |
| Neural input fusion and preprocessing | `src/unified_spatial_experiment9/models_neural.py` docstring l.1–16 |
| Exp 9 H5 / S-GEO / S-VIS numbers | Exp 9 `model_comparison.csv` `clipped_nll` (e.g. MLP H5+S-GEO 0.9383, H5+S-GEO+S-VIS 0.9376) |
| Runtime figures | Exp 9 `tables/training_time_summary.csv`, `tables/training_time.csv` |
| Checkpoint size | `du -sh data/interim/unified_spatial_experiment9/checkpoints` (31 GB) |
| Nadeau & Bengio (2003) | `results/unified_benchmark_audit_2026-12-07/references.bib` l.305ff (not re-verified against the publisher) |
| Gneiting & Raftery (2007) | progress report bibliography (verified in Request 1) |

## Not used

- No final-test data, and no model training.
- No modification of any existing file.
- No web sources.
