# Continuation instructions (experiment 8)

All commands run from the repository root with the project virtual environment (`.venv/bin/python`).
Nothing here touches the 83 final-test matches; every loader refuses them.

## 0. Machine rules (learned during this experiment)

- **One model family per process.** Never import torch in an XGBoost or MLR worker. Loading torch,
  xgboost and scikit-learn together crashed with SIGSEGV in libomp (`runtime_incident_2026-12-08.md`).
  The workers check this at start-up (`assert_runtime_isolation`).
- **No more than three training processes at once** on the 8 GB / 8-core machine. A fourth Python job
  (for example an audit loading the full feature table) caused heavy swapping at 21:13 on 2026-12-08.
  Run audits and evaluation only when at most two workers are active.
- **Keep the machine awake:** `caffeinate -dims` must run for long jobs (`pgrep -fl caffeinate`).

## 1. Status at any time

```bash
cat results/spatial_features_experiment8_2026-12-08/PROGRESS.md
tail -5 results/spatial_features_experiment8_2026-12-08/logs/worker_*.out
```

Every (arm, family, configuration, fold) is checkpointed atomically in
`data/interim/spatial_features_experiment8/checkpoints/<arm>/<family>/<config>/fold<k>/`.
- **Contents:** `meta.json`, `proba.npy`, `row_id.npy` and the model file.
- **Resume:** a resumed worker skips every checkpoint whose probability hash and shape verify, and
  recomputes the rest. Restarting a worker is therefore always safe.

## 2. Training workers (resume = re-run the same command)

```bash
OUT=results/spatial_features_experiment8_2026-12-08/logs
# XGBoost, primary matrix (14 configurations x 5 folds)
nohup .venv/bin/python -u scripts/spatial_experiment8/run_training.py --family XGB --arm primary > $OUT/worker_XGB_primary_r3.out 2>&1 &
# MLR, primary matrix, exact Newton polish (same objective and criterion; code_changes.md section 5)
VECLIB_MAXIMUM_THREADS=2 nohup .venv/bin/python -u scripts/spatial_experiment8/run_training.py --family MLR --arm primary --polish newton --gtol32 1e-4 > $OUT/worker_MLR_primary_newton_r2.out 2>&1 &
# tuning-sensitivity arms (H5, H5+S-GEO)
nohup .venv/bin/python -u scripts/spatial_experiment8/run_training.py --family XGB --arm tuning_sensitivity > $OUT/worker_XGB_tuning.out 2>&1 &
VECLIB_MAXIMUM_THREADS=2 nohup .venv/bin/python -u scripts/spatial_experiment8/run_training.py --family MLR --arm tuning_sensitivity --polish newton --gtol32 1e-4 > $OUT/worker_MLR_tuning.out 2>&1 &
# exploratory (leave-one-group-out of H5+S-GEO+S-VIS, goalkeeper sensitivity), XGBoost
nohup .venv/bin/python -u scripts/spatial_experiment8/run_training.py --family XGB --arm exploratory > $OUT/worker_XGB_exploratory.out 2>&1 &
```

**Two workers of the same family and arm** may only run together with `--reverse --yield-to-pid <PID
of the forward worker>`. The reverse worker then stops before any configuration that the forward
worker is running or will reach next, so the two never write the same fold.

## 3. Evaluation, figures, audits

```bash
.venv/bin/python scripts/spatial_experiment8/evaluate.py              # all CSV tables; skips incomplete configs
.venv/bin/python scripts/spatial_experiment8/importance.py            # permutation importance, MLR coefficients, TreeSHAP
.venv/bin/python scripts/spatial_experiment8/figures_pitch.py
.venv/bin/python scripts/spatial_experiment8/figures_results.py
.venv/bin/python scripts/spatial_experiment8/audit/reference_features.py   # independent audit 1
.venv/bin/python scripts/spatial_experiment8/audit/reference_metrics.py    # independent audit 2
.venv/bin/python scripts/spatial_experiment8/mlr_solver_validation.py --mode polish --config H1+S-GEO --fold 4
.venv/bin/python -m pytest -q tests/ > results/spatial_features_experiment8_2026-12-08/test_results.txt
.venv/bin/python scripts/spatial_experiment8/snapshot_repository_state.py results/spatial_features_experiment8_2026-12-08/post_experiment/repository_state_post.json
```

## 4. Demonstration

```bash
.venv/bin/python scripts/spatial_experiment8/demo_predict.py --list-matches 5
.venv/bin/python scripts/spatial_experiment8/demo_predict.py --match-id <development id> --position 100
```

The demo prints the stored OUT-OF-FOLD predictions of the history-only model and of the spatial
model. It exits with "REFUSED" for any final-test match id.

## 5. What must never be done

- Edit `configs/actions15_360current_v1.yaml` or `configs/spatial_features_experiment8_v1.yaml` in
  place.
- Rebuild the feature table over the existing one (the builder refuses to overwrite).
- Touch historical results, or load final-test matches.
- Commit, push or open a pull request without explicit approval.
