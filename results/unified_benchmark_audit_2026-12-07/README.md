# Unified benchmark audit — 2026-12-07

Comprehensive mathematical, methodological and implementation audit of the next-event prediction
experiments, and a unified benchmark of eight model families × three feature configurations. All
results are on the canonical task `actions15_360current_v1`: 690,147 rows, 304 Tier B
development matches, experiment 2's 5 match-grouped folds, out-of-fold. **The 83 final-test
matches were not used.** Nothing was committed or pushed.

Start with **`executive_summary.md`**, then `audit_report.md`. The professor report is
`report/main.pdf` (LaTeX source `report/main.tex`). The student study guide is
`study_guide/study_guide.md`.

## Deliverables

| File | Content |
|---|---|
| `executive_summary.md` | one-page summary, verdict, main numbers |
| `audit_report.md` | full audit: findings, verification, verdicts per question |
| `mathematical_verification.md` | derivations V1–V10 with code links and numerical checks |
| `dataset_reconciliation.md` | 799,951 / 799,309 / 701,144 / 690,147; the 10,997 decomposition; checks |
| `canonical_evaluation_manifest.parquet` (+ `_summary.json`) | the fixed 690,147-row evaluation set with hashes |
| `feature_definitions.md`, `feature_naming_mapping.csv` | H1/H2/H5 definitions, old-to-new naming (F0 → H1) |
| `model_definitions.md`, `training_objectives.md` | every family: model, objective, protocol, code |
| `evaluation_metrics.md`, `log_loss_and_likelihood.md` | metric definitions, strict vs clipped log loss |
| `logistic_regression_investigation.md` | multinomial vs binary/OvR, objective scaling, Markov equivalence |
| `random_forest_zero_probability_audit.md` | why RF-H5 has +∞ log loss; remedies as separate variants; RF H1/H2; re-selection diagnostic (strict selection excludes deep forests) |
| `naive_bayes_investigation.md` | categorical NB as a separate family |
| `experiment_matrix.csv` | family × window: status, provenance, protocol |
| `model_comparison.csv` | **main table** (22 primary configurations) |
| `model_comparison_by_fold.csv`, `per_class_metrics.csv` | per fold, per class |
| `historical_vs_corrected_results.csv` | all historically reported values recomputed |
| `hyperparameters.csv` | selected values per configuration and outer fold |
| `statistical_comparison.csv` | paired match-level bootstrap differences |
| `reproducibility_manifest.json` | environment, seeds, hashes, commands |
| `test_results.txt` | full test-suite output |
| `code_changes.md` | all new files; defects found and fixed |
| `limitations.md` | limitations |
| `references.bib` | references (verification status noted per entry) |
| `figures/` | 7 figures (PDF + PNG) |
| `report/` | LaTeX source and compiled PDF for the supervisor |
| `study_guide/` | study guide (`study_guide.md`) and a worked demo output (`demo_example_output.txt`) |
| `tables/` | supporting tables (selection records, identity checks, zero-probability analysis, calibration, clipping, seeds, …) |
| `audit/independent_audit.csv` | second independent audit (one row per check) |
| `pre_audit/`, `post_audit/` | repository snapshots; integrity comparison |
| `PROGRESS.md`, `progress.json`, `CONTINUATION.md` | execution tracking and resume instructions |

Predictions (git-ignored, large): `data/interim/unified_benchmark_audit/` (`predictions/`,
`training/`, `rf_remedies/`, `logs/`). Historical prediction files are read in place.

## Reproduce

See `reproducibility_manifest.json` → `commands_in_order`, and `CONTINUATION.md`. Code:
`src/unified_benchmark/`, `scripts/unified_benchmark/`, tests `tests/test_unified_benchmark_*.py`.

## Demo

```bash
.venv/bin/python scripts/unified_benchmark/demo_prediction.py --random-shot
```
