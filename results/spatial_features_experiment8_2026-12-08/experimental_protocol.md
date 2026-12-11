# Experimental protocol (experiment 8)

Registered in `configs/spatial_features_experiment8_v1.yaml` before any spatial model was
trained. One amendment (XGBoost early stopping, §4) was made before any outer-fold prediction
existed.

## 1. Task, rows, folds

- **Task:** `actions15_360current_v1`, the canonical task, used unchanged.
  - 15 classes in canonical order, companion rules K1–K3 (no K4).
  - Protocol B: the current event has a usable 360 snapshot.
  - StatsBomb index order, period 5 excluded, no cross-period targets, Ball Receipt* excluded.
- **Rows:** the 690,147 canonical Tier B rows of `canonical_evaluation_manifest.parquet`.
  - They are rebuilt through the unified loader and checked to be identical (row order, targets,
    folds) before every run.
  - No row is dropped for missing spatial values; missingness is represented explicitly.
- **Training population = evaluation population** (Protocol B): every model is trained on the
  outer-training rows of the same 690,147 rows.
- **Outer folds:** the five match-grouped folds of experiment 2 (304 matches). Leakage is checked
  in every worker.
- **Inner CV:** leave-one-inner-fold-out over the 4 outer-training folds (3 for inner training, 1
  for inner validation). This is the inner structure of experiments 5–7 and the unified benchmark.
- **Final test:** the 83 matches are never loaded. Raw loaders assert this
  (`assert_no_final_test`).

## 2. Features

- **Definitions:** `spatial_feature_registry.csv/json` and `mathematical_foundation.md`.
- **Feature table:** one table, built once (`data/interim/spatial_features_experiment8/spatial_features.parquet`,
  SHA-256 in `tables/feature_table_manifest.json`) and reused by every model.
- **History:** the one-hot encoding of the unified benchmark (`event_history.encode`).

## 3. Experiment matrix

`experiment_matrix.csv` lists 14 configurations × 2 families = 28 primary models, plus 4
tuning-sensitivity models.
- **Matched-protocol baselines:** the six history-only baselines (H1/H2/H5 × 2 families) are
  RE-FITTED under the experiment-8 protocol, so every spatial comparison is matched.
- **Historical baselines:** reported separately, after their stored predictions were verified
  (`tables/historical_baseline_verification.csv`: 6/6 reproduce the reported strict log loss, Brier
  and accuracy exactly).

## 4. Hyperparameter protocol and fairness

Computational constraint (timing measured before registration; no metric looked at):
- **XGBoost:** about 0.39 s per round on an inner-training set (8 threads).
- **MLR:** 0.1–0.4 s per L-BFGS iteration on 415k rows.
- **Infeasible alternative:** experiment 5's 20-candidate × 2,000-round search over 14
  configurations would take more than 300 h.

Every configuration of a family therefore gets the **same** tuning opportunity.

| Family | Primary protocol | Tuning-sensitivity arm |
|---|---|---|
| XGBoost | fixed θ_A = depth 6, η 0.2, min_child_weight 20, λ 10, colsample 0.75 (subsample 1, γ 0, α 0, max_bin 256). **Rounds tuned** by the pooled inner log loss of 4 lockstep inner boosters (max 3,000, patience 50; amendment: an improvement must exceed δ = 10⁻⁵ to reset patience). Refit on all outer-training rows with the selected rounds. Seed 20261208, nthread 6 | H5 and H5+S-GEO: selection over θ_A, θ_B (depth 4, mcw 1, λ 100, η 0.2; experiment 5's H5 winner) and θ_C (depth 8, mcw 50, λ 30, colsample 0.5) with the same nested CV |
| MLR | fixed C = 10 (no tuning). In the unified benchmark's nested CV over 10⁻⁴ … 10⁴, all 15 history-only fold selections were C ∈ {1, 10}, with pooled inner LL differences ≤ 4×10⁻⁶ | H5 and H5+S-GEO: nested CV over C ∈ {1, 10, 100} (warm-started path, preprocessor refitted per inner split) |

**Why these θ_A values.** θ_A uses mid-grid values of experiment 5's space; none is on a grid edge.
η = 0.2 avoids the 2,000-round cap that bound XGB-H5 at η = 0.1 (the boundary finding of the unified
benchmark).

**Amendment (17:25, inner curves only).** The strict "any improvement resets patience" rule made
XGB-H1 improve by about 10⁻⁶ nats per 100 rounds past round 1,200, which would push every
configuration to the cap (about 70 h).
- **Change:** an improvement must now exceed δ = 10⁻⁵ nats to reset patience.
- **Unchanged:** the selection is still argmin over all trained rounds.
- **Status:** no outer prediction existed at that time.

**Not claimed:** absolute fairness across families. The comparisons of interest are WITHIN a family
(history-only vs history + spatial under identical tuning).

**Selection rule.** Pooled strict inner log loss; ties go to the smaller C or the earlier
candidate. All attempted fits and their curves, iteration counts, gradients and convergence flags
are stored in each checkpoint's `meta.json` and summarised in `tables/`.

## 5. Preprocessing isolation

- **XGBoost:** no fitted preprocessing. Raw values are used, NaN natively.
- **MLR:** the `SpatialPreprocessor` (missing indicators, means, standard deviations) is fitted on
  the outer-training rows for the refit, and on the inner-training rows for each inner fit. One-hot
  levels are fixed by the registry.
- **No full-data statistics:** no statistic of the full dataset or of a validation partition is
  used. A unit test checks this.

## 6. Evaluation

- **Evaluator:** `src/unified_benchmark/evaluation.py`, imported unchanged.
- **Metrics:** strict log loss (primary), clipped log loss (labelled), unscaled Brier, accuracy,
  macro-/weighted-F1, per-class precision / recall / F1 / AP, Shot AP, and calibration (reliability
  of the top class and per-class expected calibration error, 15 equal-width bins).
- **Δ_spatial** = L(history-only) − L(history + spatial), with the relative improvement
  Δ / L(history-only).
- **Bootstrap:** paired match-level bootstrap, 1,000 replicates, seed 7, observation-weighted
  pooled metric. The match-weighted mean difference is reported separately.
- **Confirmatory tests:** H1 / H2 / H5 vs + S-GEO for each family, with a Holm adjustment over the
  three windows within a family. The bootstrap p-value is approximated as 2·min(share ≤ 0,
  share ≥ 0); resolution 10⁻³.
- **Everything else** is descriptive.

## 7. Interpretability (development only; outer-validation predictions only)

- **Grouped permutation importance:** XGB-H5+S-GEO+S-VIS, outer fold models. Each feature group is
  permuted within the outer-validation fold, 3 repeats, seed 11. The result is the increase in
  strict log loss.
- **MLR coefficients:** standardised spatial coefficients of MLR-H1+S-GEO. They are stated
  relative to the reference class via softmax centring, i.e. per class minus the class mean.
- **TreeSHAP:** XGBoost `pred_contribs` on 20,000 seeded outer-validation rows of fold 0, aggregated
  per feature and per class.
- **Gain importance:** not used as evidence.

## 8. Runtime and reproducibility

- **Runtime isolation:** each model family runs in its own process (`runtime_incident_2026-12-08.md`).
- **Checkpoints:** each (arm, family, configuration, fold) is checkpointed atomically and verified
  on resume.
- **Commands:** see `CONTINUATION.md` and `reproducibility_manifest.json`.
