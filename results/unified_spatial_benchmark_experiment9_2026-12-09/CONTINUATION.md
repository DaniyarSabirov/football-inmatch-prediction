# Experiment 9 — how to resume

Everything is resumable from verified per-fold checkpoints; nothing needs to be restarted by hand.

## State files
- `progress.json` / `PROGRESS.md`: one task per (arm, variant, configuration, fold), plus incidents. Statuses:
  pending, running, completed, verified, failed, reused, not_applicable, blocked, skipped.
- Checkpoints: `data/interim/unified_spatial_experiment9/checkpoints/<arm>/<variant>/<config with + -> _>/fold<k>/`
  `proba.npy`, `row_id.npy`, `meta.json` (`complete: true` written last; SHA-256 of `proba.npy` recorded);
  neural fold models in `model.pt`, HMM parameters in `hmm.json`. Writes are atomic (`fold<k>.tmp` → rename).
  A worker re-run skips every (config, fold) whose checkpoint passes `common.is_complete` (shape, finiteness,
  row sums, hash, number of outer-validation rows). Neural training also checkpoints every epoch to `resume.pt`
  in the fold directory and resumes from it.
- Logs: `logs/worker_<FAMILY>_<arm>_<stamp>.log`, `logs/queue_<name>.out`, `logs/schedule.out`.

## Processes (8 GB machine)
- One model family per process (torch never shares a process with xgboost or sklearn.ensemble).
- `run_queue.sh <name> "<worker args>" ...` runs worker invocations sequentially.
- `run_schedule.sh A|B|C <wait-pid> ...` chains queues into three slots (at most two heavy workers and one
  light/medium worker):
  - A (non-torch heavy): XGB queue → resume the paused MLR worker → RF primary, RF exploratory, RF λ-inner-CV;
  - B (torch heavy): LSTM primary → LSTM tuning (candidates 0, 2), seeds (1, 2), leave-one-group-out;
  - C (light/medium): SMARKOV → HMM → HNB primary + exploratory → MLP primary, tuning, seeds, exploratory.
- `caffeinate -dims` (pid recorded in `logs/schedule.out` / PROGRESS) prevents sleep for the whole run; it is
  stopped only after the full assignment is finished.

## Resuming after an interruption
1. `ps -axo pid,stat,command | grep -E "run_worker|run_queue|run_schedule"`: never start a second worker of a
   family whose worker is alive (a stopped `T` process is paused, resume it with `kill -CONT <pid>`).
2. Re-launch the missing queue(s) with the same arguments (see `run_schedule.sh`); completed folds are skipped.
3. When training is finished: `evaluate.py` → `audit/leakage_audit.py --part neural|xgb` →
   `audit/reference_metrics.py` → `importance.py --part neural|count` → `make_figures.py` → `build_report.py` →
   `write_manifest.py` → `snapshot_repository_state.py --post`.

## Incident log
- 2026-12-09 18:03 — memory thrashing with three heavy workers (XGB 3.8 GB, MLR 2.7 GB, LSTM 2.4 GB, IDE 2.7 GB;
  ~50k swap-ins / 5 s, load 38). The MLR worker was paused with SIGSTOP (not killed: its finished folds are
  checkpointed and the running fold continues when resumed). The input loader was reduced to the model columns
  (0.74 GB peak; values verified identical). Thereafter at most two heavy workers run at once (`run_schedule.sh`).
- 2026-12-09 18:12 — the first `run_schedule.sh` launch passed its arguments as one word (zsh does not split
  unquoted variables); no slot matched and nothing ran. Re-launched with explicit arguments at 18:12:50.
- 2026-12-09 23:12 – 2026-12-10 07:22 — performance amendments (see `performance/README.md`): fold-claim locks,
  lock-aware worker pools (`run_pool.sh`), 1-thread torch lanes (bitwise identical, verified), order-fixed RF
  probability sum (bitwise independent of n_jobs, verified; before any RF fold), adaptive-concurrency
  `supervisor.py` (pause/resume on swap pressure, retries, deferred lane launches). Several workers of the SAME
  family may now run at once, but only lock-aware ones (started after 23:00 on 9 Dec); an old lock-unaware
  worker must not be run next to a pool of the same family.
- 2026-12-10 07:21 — slot A scheduler stopped by the operator (its roles were taken over by the supervisor's
  deferred launches). MLR had completed at 05:26 (85/85); the deferred `mlr_pool` found nothing to do.
