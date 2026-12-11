# Experiment 9: computational performance amendments (2026-12-09/10)

Scope: these changes affect scheduling and execution speed only. No model, feature configuration, fold,
hyperparameter grid, convergence criterion, metric or audit was removed or changed. Every change that could
affect arithmetic was checked for bitwise equivalence before it was used. The machine is an Apple M1 (4P+4E
cores) with 8 GB RAM, of which PyCharm uses about 3.4 GB.

## 1. Changes applied

| # | Change | Where | Equivalence evidence |
|---|---|---|---|
| P1 | **Fold-claim locks.** `common.claim/release` create `O_CREAT\|O_EXCL` lock files in `data/interim/unified_spatial_experiment9/locks`; the lock of a dead owner is taken over. Several workers can therefore share one queue without training a fold twice. | `src/unified_spatial_experiment9/common.py`, `run_worker.py` main loop | `tests/test_unified_spatial_experiment9.py::test_fold_claim_is_exclusive_and_stale_locks_are_taken_over` |
| P2 | **Worker pools.** `run_pool.sh <name> <N> ...` starts N lock-aware members of one queue, staggered by 20 s. | `scripts/unified_spatial_experiment9/run_pool.sh` | P1 (a fold's result does not depend on which member trains it) |
| P3 | **Torch threads override** `E9_TORCH_THREADS` (recorded as `torch_threads` in the fold meta). The pools use 1 thread. | `run_worker.py` | `equivalence_LSTM_H1_fold0.json`: the LSTM H1 fold 0 re-run with 1 thread is bitwise identical to the stored 2-thread checkpoint (same prediction sha256 `c6395ec1…`, same best epoch 15, max \|Δp\| = 0); 211 s vs 400 s |
| P4 | **Row-subset preprocessing** for the neural families: the design is built only for the fit/stop/validation rows and the full spatial matrix is freed during training (lower peak RSS). | `run_worker.py::fold_neural` (`row_subset_preprocessing: true` in meta) | Same evidence as P3 (the re-run used the new code path) |
| P5 | **Order-fixed RF probability sum.** sklearn's threaded `predict_proba` accumulates in an order that depends on `n_jobs` (differences ~2e-16). It is replaced by a fixed-order per-tree sum, so results are bitwise independent of `n_jobs`. **No RF fold existed before this change.** | `src/unified_spatial_experiment9/models_rf.py` | `equivalence_RF_njobs.json`: n_jobs 1/3/6 give max \|Δp\| = 0 (validation and OOB); 5.0 s / 2.0 s / 1.2 s; `test_rf_probabilities_do_not_depend_on_n_jobs` |
| P6 | **`E9_RF_NJOBS` override** (recorded as `n_jobs` in the meta). | `run_worker.py::fold_rf`, λ inner-CV arm | P5 |
| P7 | **Adaptive-concurrency supervisor:** SIGSTOP the newest worker when swap-ins exceed 25,000 per 10 s in 3 consecutive samples (never fewer than 2 running workers); SIGCONT after 5 calm samples; retry failed queue invocations up to 3×; deferred launches of additional lanes when earlier queues exit. Samples are logged in `supervisor_samples.csv`. | `scripts/unified_spatial_experiment9/supervisor.py` | Scheduling only |
| P8 | **Extra lanes for the critical path:** a 2-member LSTM pool (23:12), an MLP pool member (23:15), RF lanes 2 and 3 (07:21), and LSTM sensitivity-arm lanes 2 and 3 (07:22). | `logs/schedule.out`, `logs/supervisor.out` | P1–P6 |
| P9 | **Not changed for MLR.** BLAS threads stay at `VECLIB_MAXIMUM_THREADS=2` for every MLR fold, because Accelerate's summation order may depend on the thread count. The MLR 2-lane pool (deferred launch `mlr_pool`) found all 85 folds already finished and exited without training. | `supervisor.py` | n/a |

## 2. Options evaluated and rejected

- **MPS (Apple GPU) for LSTM/MLP.**
  - LSTM step time: MPS 8.65 ms, versus CPU 30 ms with 1 thread and 44 ms with 2 threads (both under contention).
  - MPS is deterministic from run to run, but its training trajectory differs from the CPU runs: the maximum parameter difference after 300 steps was 0.27, because dropout RNG and kernels differ. Results would therefore not be comparable with the CPU folds already trained, or with Experiments 6C and 8.
  - The MLP fails on MPS under deterministic algorithms: `embedding_dense_backward_mps` has no deterministic implementation.
  - Decision: **rejected**.
- **More BLAS threads for MLR:** not adopted, because it might not be bitwise neutral (P9).
- **Reducing work** (fewer folds, configurations, arms, epochs or replicates, or looser tolerances): not allowed by the assignment and not done.

## 3. Measured throughput

Median fold seconds come from `throughput_*.json`; all were measured on the loaded machine.

| Family | 2 threads | 1 thread | Note |
|---|---|---|---|
| LSTM | 654 s | 312 s | 1 thread is faster per lane **and** frees a core for a second lane |
| MLP | 239 s | 118 s | |
| RF | – | 362 s (3 lanes) | 25 RF folds completed in the hour before 07:22 (3 lanes) |
| MLR | – | 360 s (median) | `VECLIB_MAXIMUM_THREADS=2`, single lane |
| XGB | – | 698 s (median) | `nthread` from the configuration |

- **Before the amendments (23:17, 9 Dec):** the projection was LSTM 18.7 h, MLR 12.9 h and RF 36.7 h. The RF figure was a prior estimate, later shown to be far too pessimistic.
- **After them (07:22, 10 Dec):** MLP, MLR, XGB and HNB were complete; LSTM had 53 folds left and RF 56.
- **ETA history:** `eta_history.csv`.

## 4. Incident: thrashing at 18:03 (9 Dec)

Swap-ins exceeded about 60k per 10 s while five heavy workers ran. MLR worker 8917 was paused (SIGSTOP) and
resumed at 01:21 by slot A once the XGB queue had exited. It finished all MLR folds at 05:26. No fold was
lost: checkpoints are written atomically (`<dir>.tmp`, then a rename, with `meta.complete` last).
