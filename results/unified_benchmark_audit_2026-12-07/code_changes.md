# Code changes

**No tracked file of the repository was modified** (`git diff --stat` empty at every check; the
post-audit snapshot compares hashes of all historical code paths, configurations, datasets,
predictions and result directories with the pre-audit snapshot — `post_audit/integrity_check.json`).
Historical experiments 1–7 keep their code, data and results byte-for-byte. Nothing was
committed, pushed or opened as a pull request.

All changes are **new, untracked files**:

| Path | Lines | Purpose |
|---|---:|---|
| `configs/unified_benchmark_audit_v1.yaml` | 49 | new benchmark configuration (grids, remedies, runtime, evaluation); points to the unchanged canonical task config |
| `src/unified_benchmark/__init__.py` | 3 | package |
| `src/unified_benchmark/registry.py` | 91 | classes, feature configurations H1/H2/H5, family codes, historical-name mapping |
| `src/unified_benchmark/data.py` | 111 | verified loading of the canonical rows/folds (hash checks against both historical manifests, final-test exclusion assertion); manifest builder |
| `src/unified_benchmark/evaluation.py` | 189 | centralized evaluator (strict/clipped NLL, Brier, decisions, AP, cluster bootstrap with +∞) |
| `src/unified_benchmark/fast_models.py` | 237 | Frequency, Markov back-off, categorical Naive Bayes, MLR; nested CV |
| `src/unified_benchmark/trainers.py` | 414 | generic MLP (variable input width), wrappers around the unchanged LSTM and RF code, per-fold checkpointed training |
| `src/unified_benchmark/progress.py` | 103 | locked progress.json / PROGRESS.md |
| `scripts/unified_benchmark/snapshot_repository_state.py` | 108 | pre/post-audit integrity snapshot |
| `scripts/unified_benchmark/reconcile_dataset.py` | 164 | rebuild from raw, row-count reconciliation, manifest |
| `scripts/unified_benchmark/verify_feature_equivalence.py` | 136 | bit-identical re-prediction of all stored historical models from registry windows |
| `scripts/unified_benchmark/verify_generic_trainers.py` | 103 | generic MLP/LSTM drivers reproduce 6B/6C seeds, row counts and one full fit |
| `scripts/unified_benchmark/run_fast_models.py` | 75 | FREQ / MARKOV / NB / MLR runs |
| `scripts/unified_benchmark/train_worker.py`, `supervise_training.py` | 38 + 137 | detached, resumable training of MLP/LSTM/RF H1/H2 |
| `scripts/unified_benchmark/rf_remedies.py` | 221 | RF zero-probability remedies (inner-CV tuned variants) |
| `scripts/unified_benchmark/investigate_logistic.py` | 117 | sklearn objective / multinomial vs OvR / saturation checks |
| `scripts/unified_benchmark/evaluate_all.py` | 345 | evaluation of every configuration, tables, bootstrap |
| `scripts/unified_benchmark/demo_prediction.py` | 91 | read-only study-guide CLI |
| `scripts/unified_benchmark/rf_mixture_grid_extension.py` | — | RF mixture λ grid down to 1e-12 (inner CV; outer values descriptive) |
| `scripts/unified_benchmark/rf_reselect.py` | 127 | diagnostic: RF candidate re-selected under an a-priori mixture λ = 1e-6 |
| `scripts/unified_benchmark/rf_reselect_lambda_sensitivity.py` | 60 | inner-only robustness of the re-selection to λ |
| `scripts/unified_benchmark/calibration_summary.py`, `collect_tables.py`, `latex_tables.py` | — | calibration table, hyperparameter/matrix tables, LaTeX tables |
| `scripts/unified_benchmark/independent_audit.py` | — | second independent audit (I1) |
| `scripts/unified_benchmark/write_reproducibility_manifest.py` | 89 | reproducibility manifest |
| `tests/test_unified_benchmark_rf_remedies.py` | — | 4 RF remedy tests |
| `scripts/unified_benchmark/make_figures.py` | — | figures |
| `tests/test_unified_benchmark_evaluation.py` | 234 | 15 evaluator tests |
| `tests/test_unified_benchmark_models.py` | 110 | 9 model / window tests |

Generated, git-ignored artefacts: `data/interim/unified_benchmark_audit/` (predictions, fold
checkpoints, logs, status).

## Defects found and fixed during the audit (all in NEW code)

| # | Where | Defect | How found | Fix |
|---|---|---|---|---|
| 1 | `fast_models.MarkovBackoff.predict_proba` | `IndexError` when no context of some length reaches the minimum count (empty level table) | synthetic edge-case test | skip empty levels |
| 2 | `reconcile_dataset.py` | positional indexing of a pandas Series by a boolean mask; `.to_numpy()` on an ndarray | crash on first run | numpy arrays throughout |
| 3 | `reconcile_dataset.py` check "cached table equals rebuilt" | NaN vs `<NA>` treated as different (only at the 642 period-final rows; data hashes identical) | check reported `false` | NA-aware comparison |
| 4 | `scripts/__init__.py` (temporarily created) | could change import resolution of existing tests | review | removed; the demo imports via an explicit path |
| 6 | `investigate_logistic.py` saturation check | a single fit at C = 1e8 reported a deviation of 0.95 from the Markov MLE; the fit had not converged (zero-count transitions drive logits to −∞) | result contradicted theory; diagnosed with a C sweep | replaced by a C sweep with convergence flags (converges up to 1e4, deviation ∝ 1/C) |
| 7 | `evaluate_all.py` | kept every 690,147×15 matrix in memory (~4 GB for ~50 configurations; 8 GB machine) and attached the share of matches with better strict NLL only to the last metric row of each pair | review before the first full run | per-configuration analyses inside the loop; only matrices needed for identity checks retained; parquet columns read selectively; share attached to every row |
| 8 | `make_figures.py` | figure 1 silently omitted values beyond the axis (Naive Bayes H2/H5); figure 2 had misaligned rows | visual inspection of the rendered PNGs | off-scale values annotated; single-panel forest plot |
| 9 | `random_forest_zero_probability_audit.md` (an earlier draft, before the RF H1/H2 runs finished) | **Wrong scientific conclusion**: it said that zeros are not why RF ranks behind XGBoost/MLP, because smoothing the selected forest left a 0.020 gap | the RF H1 runs showed every candidate except depth 8 was +∞ in inner CV, so the selection itself was suspect | `rf_reselect.py` re-selects under an a-priori mixture; the gap closes to +0.0008; documents corrected and the correction stated explicitly |
| 10 | `independent_audit.py` selection check (MLP/LSTM/RF H1/H2) | compared the record's `inner_log_loss`, which is rounded to 12 decimals, with the unrounded minimum at tolerance 1e-15, so all 30 checks failed although every selection was correct | first full run of the strengthened audit (30 FAIL) | compares the selected *index* with the argmin of the unrounded scores (stricter), and the value to 1e-11 |
| 11 | `independent_audit.py` integrity check | required the config-file set to be identical, so it failed on this audit's own new `configs/unified_benchmark_audit_v1.yaml` (no pre-existing file changed) | same run (1 FAIL) | every pre-audit entry must be unchanged; only explicitly listed audit-created files may be added |
| 5 | `verify_generic_trainers.py` docstring | claimed row-hash comparison, but the check compares row *counts* (row identity follows from the bit-identical fit) | self-review | docstring corrected |

## Defects / issues found in HISTORICAL code (not modified; documented only)

See `audit_report.md` §"Findings". No historical computation was found to be wrong; the issues
are naming (F0 meaning "one observed event"), the historical `markov2` treatment of sequence
starts (back-off instead of a `<START>` context — a modelling choice, reproduced exactly), the
infinite strict log loss of RF-H5 (a property of unsmoothed forests, correctly reported by
experiment 7), and protocol differences between families (tabulated in `model_definitions.md`).
