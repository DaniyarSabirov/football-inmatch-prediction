# Code changes (experiment 8)

All changes are **new files**. No historical module, configuration, dataset or result was
modified. The pre- and post-experiment repository snapshots prove this (`pre_experiment/`,
`post_experiment/`). Nothing was committed.

## New files

| Path | Purpose |
|---|---|
| `configs/spatial_features_experiment8_v1.yaml` | Registered experiment configuration (matrix, hyperparameters, evaluation) |
| `src/spatial_experiment8/geometry.py` | Coordinate transform, distances, goal angle, hull, polygon clipping, exact disc–polygon area |
| `src/spatial_experiment8/registry.py` | Feature registry (50 model features in 5 groups + diagnostic columns) |
| `src/spatial_experiment8/extraction.py` | Causal per-row feature extraction (causal orientation + causal team identity) |
| `src/spatial_experiment8/data.py` | Canonical manifest load and verification, feature-table loading with row alignment checks |
| `src/spatial_experiment8/models.py` | Preprocessor, LBFGSMLR, XGBoost design and lockstep early stopping, runtime-isolation guard |
| `src/spatial_experiment8/evaluation.py` | Checkpoint assembly with hash checks, historical predictions, paired match bootstrap |
| `src/spatial_experiment8/progress.py` | Atomic `progress.json` / `PROGRESS.md` |
| `src/spatial_experiment8/reporting.py` | Markdown table helper (no new dependency) |
| `scripts/spatial_experiment8/*.py` | Snapshot, feature build, quality report, coordinate audit, training, evaluation, figures, demo |
| `tests/test_spatial_experiment8_geometry.py` | 29 geometry tests |
| `tests/test_spatial_experiment8_models.py` | 15 model / causality / isolation tests |

**Imported unchanged:**
- `src/unified_benchmark/evaluation.py` (metrics, bootstrap convention);
- the unified loaders and `event_history.encode`;
- `orientation_resolution.resolve_causal_orientations`;
- `team_identity.resolve_match_team_identity(causal=True)`.

## Changes made during the experiment

### 1. Runtime crash (SIGSEGV in libomp), 16:28

See `runtime_incident_2026-12-08.md`.

**Cause.** An ad hoc solver benchmark loaded xgboost (Homebrew libomp), scikit-learn (bundled
libomp) and torch (its own libomp) in one process.
- The minimal reproduction hangs in 6 of 6 runs.
- With `OMP_NUM_THREADS=1` it crashes with SIGSEGV in 3 of 3 runs.

**Changes in `models.py`:**
- no torch import anywhere in experiment 8 (the MPS solver idea was dropped);
- lazy xgboost import;
- one model family per process;
- `assert_runtime_isolation()` is called at worker start-up;
- explicit thread counts.

**Data:** no artefact existed when the crash happened. The feature table hash was re-verified
afterwards. The full test suite passed (779 tests).

### 2. MLR solver

The scikit-learn `lbfgs` path took about 300 s and 800+ iterations per fit. It was replaced by
`LBFGSMLR`:
- the same objective as scikit-learn;
- a float32 L-BFGS-B phase followed by a float64 polish;
- convergence criterion: float64 max-abs gradient ≤ 10⁻⁶.

**Equivalence checks:**
- Unit test: it equals `sklearn.LogisticRegression` within 2·10⁻⁶ in probability.
- Real data: the re-fitted MLR-H1 matches the stored unified-benchmark MLR-H1 within 2.5·10⁻⁷ in
  strict log loss, and argmax agrees on 100 % of rows.

### 3. XGBoost early-stopping amendment, 17:25

**Change:** `min_delta: 1.0e-5` was added to the `xgboost` section of the configuration.

**Code:** `lockstep_curve` resets patience only on improvements larger than
max(min_delta, 10⁻¹²). The selected rounds are still the argmin of the whole pooled inner curve.
Test: `test_lockstep_min_delta`.

**Reason:** computational. The XGB-H1 fold-0 inner curve improved by about 10⁻⁶ nats per 100
rounds at round 1,200, which would take every configuration to the 3,000-round cap (about 70 h).

**Timing:** made before any outer-fold prediction of any XGBoost model existed. The first XGB worker
was stopped and restarted; it had no checkpoint.

### 4. Configuration hash recorded in MLR checkpoints

- **What happened:** the MLR worker loaded the configuration at 17:10, before the amendment, but
  hashes the file each time it writes a checkpoint.
- **Result:**
  - MLR-H1 folds 0–3 record `config_sha256 = e61ae6e98e35…` (pre-amendment);
  - every later checkpoint records `a356251f491f…` (amended).
- **Verified:** deleting the 7 amendment lines (comment block + `min_delta`) from the current
  file reproduces `e61ae6e98e3532bd254c82f6fa58260ef496a0c4a9f415474d542365316b9479` exactly.
  The amendment is therefore the ONLY difference.
- **Effect on MLR:** none. The amendment touches the `xgboost` section only, so all MLR checkpoints
  come from identical MLR settings.
- **Assembly:** the assembly accepts exactly these two hashes.

### 5. MLR solver amendment: exact Newton polish (2026-12-08 21:00, computational)

**Observation.** The original float64 L-BFGS-B phase reached its 3,000-iteration cap on
MLR-H1+S-GEO. Four of five folds missed the registered criterion: final max-abs gradient
1.0–1.9·10⁻⁶ against ≤ 10⁻⁶. Each fold took 27–35 min, and the remaining spatial MLR models were
projected to take about 25 h.

**Change.** New, opt-in code; the default path is unchanged:
- `models.mlr_hessian64`: the exact Hessian of the same objective, built from row chunks;
- `models.newton_polish`: damped Newton with an eigendecomposition solve, which excludes the single
  intercept-shift null direction, and Armijo backtracking;
- `LBFGSMLR(polish="newton", gtol32=...)`;
- `run_training.py --polish newton --gtol32 1e-4`.

**Unchanged:** the objective, C, the convergence criterion (float64 max-abs gradient ≤ 10⁻⁶; Newton
iterates to ≤ 2.5·10⁻⁷) and the data.

**Tests.**
- `test_mlr_hessian_matches_finite_differences_of_gradient`: also checks positive semi-definiteness
  with exactly one null direction.
- `test_newton_polish_equals_sklearn_and_lbfgs`: agrees with sklearn within 2·10⁻⁶ and with L-BFGS
  within 10⁻⁷ for C ∈ {0.01, 1, 100}.
- `test_lbfgs_default_polish_unchanged`.

**Real-data validation** (`scripts/spatial_experiment8/mlr_solver_validation.py`,
`tables/mlr_solver_validation.csv`):

| Check | Result |
|---|---|
| Refit of MLR-H5 fold 0 with Newton vs the stored converged L-BFGS checkpoint | validation log-loss difference −4.0·10⁻⁷, argmax agreement 100 %, max \|Δp\| 8.4·10⁻⁴; 338 s instead of 748 s; final gradient 2.7·10⁻⁸ |
| Newton polish of the stored, non-converged MLR-H1+S-GEO fold 0 | 1 Newton step: gradient 1.0·10⁻⁶ → 1.1·10⁻⁸; objective decrease 4.7·10⁻⁸; validation log-loss change +8.4·10⁻⁷; argmax agreement 0.999993 |

**Use.**
- A second MLR worker (`--polish newton`, reverse order, `--yield-to-pid` of the original worker)
  fits the configurations that the original L-BFGS worker had not reached. The original worker was
  NOT interrupted.
- Every checkpoint records `refit.polish`. Checkpoints without the field come from the L-BFGS
  default; checkpoint metadata also records `mlr_solver` from 21:00 on.
- Both solvers minimise the same strictly convex objective to the same criterion, so they target
  the same unique optimum. The measured difference is ≤ 10⁻⁶ nats, three or more orders of magnitude
  below the effects compared.

**Non-converged checkpoints.**
- The registered protocol flags non-converged fits; it does not replace them. The stored
  MLR-H1+S-GEO checkpoints are therefore kept unchanged and flagged in
  `tables/training_summary.csv`.
- The Newton-polished predictions are stored separately (`data/interim/.../solver_validation/`)
  and reported as a sensitivity analysis.

**Addendum (22:58): float32-product Hessian.**
- **Change:** `--hessian-float32` forms the per-chunk Hessian products in single precision and
  accumulates them in float64. It is used for the MLR tuning-sensitivity arm, 13 fits per fold.
- **Unchanged:** the Newton direction is approximate, but the objective, gradient, line search and
  convergence test stay exact float64, so the optimum and the criterion are unchanged.
- **Test:** `test_float32_hessian_newton_reaches_same_optimum` (probabilities within 10⁻⁷; Hessian
  entries within 10⁻⁵).

**Outcome of the float32-Hessian option (MLR tuning arm):**
- All 120 inner fits converged.
- 9 of 10 refits converged.
- The H5 fold-3 refit (C = 1) reached the 50-iteration Newton cap at max-abs gradient 1.7·10⁻⁶ (criterion
  10⁻⁶). The single-precision Hessian slows the final convergence at small C.
- As registered, this fit is flagged, not replaced (`tables/training_summary.csv`). The comparable
  polish checks of section 5 bound the effect of a gradient of this size at ≤ 5·10⁻⁶ nats.
