# Independent audit of experiment 8

Two audits were run with reference code that imports **nothing** from `src/`, plus a set of
cross-checks inside the production pipeline. All inputs are development data; the final-test ids are
read from the split manifest and refused before any file is opened.

## Audit 1: spatial features (`scripts/spatial_experiment8/audit/reference_features.py`)

**Sample.** 40 seeded development matches (seed 424242) and 50 rows per match = 2,000 rows.
- Rows were eligible when the production causal identity made no correction, the actor flag is on
  the own team, the snapshot orientation is resolved, and no point is unresolved or invalid.
- Elsewhere the reference has no independent identity resolution, so those rows are not compared.

**Independent methods:**

| Item | Method |
|---|---|
| JSON reading | raw StatsBomb JSON, read directly |
| Roles | raw `teammate` / `actor` flags |
| Convex hull | Qhull (`scipy.spatial.ConvexHull`) |
| Point-in-polygon and point-in-triangle | `matplotlib.path` |
| Polygon and disc–polygon areas | dense-grid quadrature: 0.1 m cells for the pitch, 0.05 m for the discs |
| Goal opening angle | law of cosines (arccos) |

**Tolerances:** 10⁻⁹ in general; 5·10⁻³ for the pitch fraction and 10⁻² for the local fractions (the
grid's boundary error).

| Result | Value |
|---|---|
| values compared (47 features × 2,000 rows) | 94,000 |
| agreement | **0.999979** |
| only disagreements | `actor_goal_opening_angle`, 2 rows, \|Δ\| ≤ 2.1·10⁻⁸ rad |

**Goal-angle disagreements.** These are the arccos precision loss near angle 0 (actor on the
goal-line extension). This is the documented reason production uses atan2, so the production values
are the more accurate ones.

**Independent orientation check** (every row of the 40 matches; geometric criterion = is the raw
actor point nearer the event location than the rotated one?):

| Production label | Rows | Raw actor point nearer | Median actor–location distance after correction (SB) |
|---|---:|---:|---:|
| NORMAL | 87,413 | 0.9996 | 1.5·10⁻⁶ |
| ROTATED_180 | 2,513 | 0.0000 | 0.94 |

Outputs: `reference_feature_comparison.csv`, `reference_feature_agreement_by_feature.csv`,
`reference_feature_summary.json`.

## Audit 2: evaluation (`scripts/spatial_experiment8/audit/reference_metrics.py`)

**Re-assembly.** All 38 out-of-fold prediction sets (28 primary, 4 tuning-sensitivity, 6 exploratory) were re-assembled directly from the
checkpoint files. For every set it checked:
- the probability hash;
- exact outer-fold membership;
- valid probabilities;
- that no final-test match is present.

**Recomputation.** Metrics and match bootstrap were re-implemented in plain numpy, with its own
resampler (default_rng(2027), 1,000 replicates).

| Check | Result |
|---|---|
| max \|Δ\| strict log loss / Brier / accuracy / macro-F1 vs `model_comparison.csv` | 2.2·10⁻¹⁶ |
| max \|Δ\| of the 56 comparison point estimates | 8.5·10⁻¹⁵ |
| max shift of a 95 % interval endpoint, relative to the interval width | 0.063 (statistical; different draws) |
| agreement of the "interval excludes 0" decision | 56 / 56 |
| Holm adjustment of C1–C3 reproduced | yes |
| final-test rows | 0 |
| **verdict** | **PASS** |

## Cross-checks inside the pipeline

**Feature table and pitch figures.**
- The feature table hash (`d6224a9a…`) was re-verified before every run.
- For the 4 pitch-figure examples, features recomputed with `extraction.row_features` equal the stored
  table exactly (`tables/pitch_example_consistency.csv`).

**Matched baselines vs historical predictions** (`tables/matched_vs_historical.csv`):
- **MLR-H1/H2/H5:** within 2·10⁻⁵ nats; argmax agreement ≥ 0.9999.
- **XGB-H1/H2/H5:** 1–4·10⁻⁴ nats worse than experiment 5's fully tuned models, as expected from the
  reduced tuning.

**Interpretability.**
- The reloaded XGBoost fold models reproduce their stored out-of-fold probabilities (checked to 10⁻⁶
  before every permutation run).
- TreeSHAP local accuracy: max \|Σ contributions − margin\| = 8.6·10⁻⁶ (float32).

**MLR solver** (`tables/mlr_solver_validation.csv`):
- The Newton refit equals the converged L-BFGS fit within 4·10⁻⁷ nats.
- Polishing the 9 non-converged L-BFGS folds to max\|g\| ≤ 6·10⁻⁸ changes their validation log loss
  by at most 4.5·10⁻⁶ nats.
- The confirmatory Δ changes by at most 2·10⁻⁶ (C1-polished, C3-polished in
  `bootstrap_comparisons.csv`).

**Timing diagnostic against an annotation artefact** (`tables/diagnostic_gain_by_time_gap.csv`).
- *Question:* is the spatial gain concentrated in simultaneous or related event pairs that share one
  snapshot?
- *Answer:* no.
  - Rows whose next event comes > 3 s later still gain +0.112 nats (XGB, H1) and +0.096 (XGB, H5).
  - Rows not annotated as related gain +0.101 (XGB, H1) and +0.050 (MLR, H1).
  - Related pairs gain about twice as much.

**Causality tests.** The truncation and future-perturbation tests pass, and the full suite passes
(see `../test_results.txt`).

## Conclusion of the audits

- **Features:** the spatial features are computed as specified, with independent geometric code.
- **Evaluation:** the reported metrics, differences, intervals and Holm adjustments are reproduced
  by independent code.
- **No sign of leakage, row misalignment or corrupted checkpoints was found.**
- **Remaining limits:** the residual limitations are methodological (see `../limitations.md`), not
  computational.
