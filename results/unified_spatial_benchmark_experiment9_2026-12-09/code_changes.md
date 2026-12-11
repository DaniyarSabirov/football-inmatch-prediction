# Experiment 9 — code changes

All experiment-9 code is NEW and untracked; no tracked file was modified (`pre_experiment/git_tracked_diff_pre.txt`
is empty and the post-experiment snapshot comparison is in `post_experiment/`). Experiments 1–8 code, configs,
datasets, checkpoints and results are read only; their hashes are compared before / after.

## New files
| path | purpose |
|---|---|
| `configs/unified_spatial_benchmark_experiment9_v1.yaml` | registered configuration (one documented amendment: HNB-…-T) |
| `src/unified_spatial_experiment9/registry.py` | 31 feature configurations, 9 discrete + `none`, variants, compatibility rules, coverage cells |
| `src/unified_spatial_experiment9/common.py` | paths, verified input loader (model columns only), stopping matches, seeds, atomic checkpoints, assembly, progress |
| `src/unified_spatial_experiment9/models_count.py` | spatial discretiser, HybridNB, S-DISC states, SpatialMarkov, HMM windowed filtering |
| `src/unified_spatial_experiment9/models_rf.py` | chunked forest with exact OOB, class prior, λ selection, mixing |
| `src/unified_spatial_experiment9/models_neural.py` | MLPFusion, LSTMFusion / FusionHead, resumable training |
| `src/unified_spatial_experiment9/sources.py` | loaders for experiment-9 / experiment-8 / unified-benchmark predictions |
| `scripts/unified_spatial_experiment9/run_worker.py` | one family per process; arms primary / tuning / seed / exploratory / rf_lambda_inner_cv |
| `scripts/unified_spatial_experiment9/run_queue.sh`, `run_schedule.sh` | sequential queues; three memory-aware slots |
| `scripts/unified_spatial_experiment9/write_registry_tables.py`, `verify_reuse.py` | registry tables; exact verification of re-used cells |
| `scripts/unified_spatial_experiment9/evaluate.py` | metrics, bootstrap, Holm, coverage, sensitivity arms |
| `scripts/unified_spatial_experiment9/importance.py` | grouped permutation importance (MLP, LSTM, RF-mix, HNB-hist-T) |
| `scripts/unified_spatial_experiment9/make_figures.py`, `build_report.py` | figures and LaTeX/PDF report |
| `scripts/unified_spatial_experiment9/audit/leakage_audit.py`, `audit/reference_metrics.py` | independent audits |
| `scripts/unified_spatial_experiment9/demo_predict.py` | read-only demo CLI (refuses final-test ids before reading data) |
| `scripts/unified_spatial_experiment9/snapshot_repository_state.py`, `write_manifest.py` | pre/post snapshot, reproducibility manifest |
| `tests/test_unified_spatial_experiment9.py` | experiment-9 unit / regression tests |

## Changes made during the run (all before the affected code produced any primary result)
- `common.load_inputs`: reads only the model and goalkeeper-diagnostic columns (memory incident 18:03); same
  alignment checks, values verified identical.
- `models_rf.fit_predict_forest`: optional `keep_models` (default False, training unchanged) for the
  interpretability script.
- `run_worker.py`: implemented the registered `rf_lambda_inner_cv` arm (`fold_rf_lambda_inner_cv`), which had
  been registered but would otherwise have re-run the primary OOB rule; no RF result existed at the time.
- `evaluate.py`: added the sensitivity / exploratory arm evaluation (`evaluate_arms`).

## Performance amendments (2026-12-09/10; execution only, results bitwise unchanged)
- `src/unified_spatial_experiment9/common.py`: `LOCK_DIR`, `claim()`, `release()`, `_pid_alive()` (fold-claim locks).
- `src/unified_spatial_experiment9/models_rf.py`: fixed-order per-tree probability sum (n_jobs-independent),
  `forest_sum_proba()`, `keep_models` flag (for the importance refit).
- `scripts/unified_spatial_experiment9/run_worker.py`: claim/re-check/release around every fold; `E9_TORCH_THREADS`,
  `E9_RF_NJOBS` overrides (recorded in meta); row-subset preprocessing in `fold_neural`; RF λ inner-CV arm.
- New: `run_pool.sh`, `run_schedule_d.sh`, `supervisor.py`, `throughput_eta.py`, `verify_performance_equivalence.py`.
- Evidence: `performance/README.md`, `performance/equivalence_*.json`; tests in `tests/test_unified_spatial_experiment9.py`.
