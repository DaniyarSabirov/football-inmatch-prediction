# Continuation instructions (resume after interruption)

**Status 2026-12-08 ~07:10 CET: the assignment is complete. No job is running and nothing remains to resume.**
The instructions below document how the results were produced. To reproduce from scratch, follow
`reproducibility_manifest.json` → `commands_in_order`.

Last edited: 2026-12-08 (originally 2026-12-07 23:15 CET). All commands from the repository root. Every step skips work
that is already saved (per-fold files, per-configuration parquet files).

## Background jobs (check first; never start duplicates)

```bash
ps aux | grep -E "caffeinate|unified_benchmark" | grep -v grep
.venv/bin/python scripts/unified_benchmark/supervise_training.py --status     # MLP/LSTM/RF H1/H2 queue
tail -3 data/interim/unified_benchmark_audit/logs/fast_models.log             # MLR-H5
```

| Job | Restart command if its process is gone | Saved per |
|---|---|---|
| keep-awake | `nohup caffeinate -dims >/dev/null 2>&1 &` | — |
| MLP/LSTM/RF H1/H2 training (30 fold jobs) | `.venv/bin/python scripts/unified_benchmark/supervise_training.py --detach` | fold, and every fit inside a fold (`*.done.pt` / `*.done.npz`) |
| MLR-H5 (full 9-value C grid) | `nohup .venv/bin/python -u scripts/unified_benchmark/run_fast_models.py >> data/interim/unified_benchmark_audit/logs/fast_models.log 2>&1 &` | configuration (finished configurations skipped) |
| RF remedies H1/H2 (after RF-H1/H2 training) | `nohup .venv/bin/python -u scripts/unified_benchmark/rf_remedies.py H1 H2 > data/interim/unified_benchmark_audit/logs/rf_remedies_H1H2.log 2>&1 &` | fold |

## Remaining pipeline after all training is complete (in order)

1. `.venv/bin/python scripts/unified_benchmark/rf_mixture_grid_extension.py H1 H2 H5`
2. `VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -u scripts/unified_benchmark/investigate_logistic.py`
3. `VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -u scripts/unified_benchmark/evaluate_all.py`
4. `.venv/bin/python scripts/unified_benchmark/calibration_summary.py`
5. `.venv/bin/python scripts/unified_benchmark/collect_tables.py`
6. `.venv/bin/python scripts/unified_benchmark/make_figures.py`
7. `.venv/bin/python scripts/unified_benchmark/latex_tables.py`, then compile `report/` with latexmk
8. Final documents: README, executive_summary, audit_report, logistic_regression_investigation, study guide §7–9, test_results.txt, reproducibility_manifest.json
9. Second independent audit, full test suite, post-audit snapshot (`.venv/bin/python scripts/unified_benchmark/snapshot_repository_state.py results/unified_benchmark_audit_2026-12-07/post_audit/repository_snapshot_post_audit.json`), integrity comparison
10. Kill only the caffeinate process started by this audit (PID in `progress.json`, task A0)

## Decisions already taken (do not redo)

- MLR-H5 is run with the full C grid {1e-4..1e4}. An early-stop option exists in
  `fast_models.nested_cv(stop_rule=...)` but is NOT used.
- RF smoothing remedies: tuned values sit at the lower grid edge by construction (selected forests
  have no inner zeros); this is documented in `random_forest_zero_probability_audit.md`.
- MLR saturation check: C sweep 1..1e8 (converges up to C = 1e4; non-convergent ≥ 1e5).

- RF re-selection diagnostic (`rf_reselect.py`, λ = 1e-6 fixed a priori) was added on 2026-12-08
  after RF H1 showed that strict selection makes every candidate except depth 8 infinite. It
  corrects an earlier RF conclusion (`code_changes.md`, defect 9).
