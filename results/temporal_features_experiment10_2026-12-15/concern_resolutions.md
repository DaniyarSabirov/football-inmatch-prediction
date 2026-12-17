# Experiment 10: resolution of the 12 methodological concerns

**Context.** The 12 concerns come from the approval message of 2026-12-15, Section 2.

**Labels.**
- **Verified**: checked against code, data or an executed test, with the evidence path given.
- **Decision**: a registered choice, with its reason.
- **Inference**: reasoning that has not been tested.

**Registration.** `configs/temporal_features_experiment10_v1.yaml`. The gate 1 log records its sha256.

**Notation.** Follows `docs/mathematical_notation_standard.md`.

---

## 1. Exact task count

**Verified by enumeration of the registration.**

**Definitions** (from `docs/model_and_feature_terminology.md`):
- A *fold task* is one family × configuration × outer fold × seed replicate.
- A *fit* is one optimisation run.

| Block | Fold tasks | Fits per task | Fits |
|---|---|---|---|
| Core: 6 configurations (H1/H2/H5 ± S, all + T) × 4 families × 5 folds | 120 | XGB 5 (4 inner lockstep boosters + 1 refit); MLR 1 (fixed C, no inner CV); MLP/LSTM 1 (with early stopping) | XGB 150, MLR 30, MLP 30, LSTM 30 |
| E3: H5+S+T-CLOCK, H5+S+T-GAP (XGB) | 10 | 5 | 50 |
| Design C: H1+T^(5), H2+T^(5) (XGB) | 10 | 5 | 50 |
| Neural seed replicates r = 1, 2: {MLP, LSTM} × {H5+T, H5+S+T} × 5 folds | 40 | 1 | 40 |
| T-MARKOV (exploratory): H1 (clock state), H2 and H5 (gap state) × 5 folds | 15 | 29 (4 inner × 7 α + 1 refit; counting only) | 435 (cheap) |
| Reproduction gate 3 (fold 0, 1 cell per family) | 4 | XGB 5, others 1 | 8 |
| **Total** | **199** | | **843** (of which 435 counting fits) |

**Not counted.**
- Smoke fits (gate 2). There were 8 (4 families × 2 configurations, 3,000 rows each). They are not results and are not reused.
- Baselines. They are reused from Experiments 8 and 9 (gate 3), so they add no tasks unless a gate fails.

**Pilot (10B).**
- XGB|H5+T and XGB|H5+S+T: 10 fold tasks, 50 fits.
- MLR|H5+T: 5 fold tasks, 5 fits.
- Together with the 4 reproduction tasks: **19 fold tasks**.

**10C (not authorised).** The remaining 199 − 19 = **180 fold tasks**.

## 2. Reproduction and compatibility check for all four families

**Decision**, registered before the re-runs (`reproduction_gates`).

**Cells re-run on fold 0 through the Experiment 10 worker, with an empty temporal block:**
- XGB|H5+S-GEO
- MLR|H5
- MLP|H5+S-GEO
- LSTM|H5+S-GEO

**Tolerances.**
- **PASS-EXACT**: max |Δp| ≤ 1e-9.
- **PASS-NUMERICAL**: identical selection (XGB rounds; neural best epoch; MLR C and convergence), and |ΔLL| ≤ 1e-5, and max |Δp| ≤ 1e-3.
- **FAIL**: all 5 baseline folds of that family are retrained in the Experiment 10 environment before any comparison.

**Results:** `tests/gate3_reproduction.{json,csv}`.

## 3. Identical keys, labels, class order, folds, preprocessing, hyperparameters and metric code

**Verified by gate 1** (`tests/gate1_input_verification.json`):
- **Manifest and rows.** The manifest equals the stored canonical manifest: 690,147 rows, row_id order, event ids and fold ids.
- **Classes.** The class order equals the canonical 15 classes, and the targets lie in 0..14.
- **Final test.** No final-test match is present.
- **Baseline cells.** All 24 stored baseline cells (4 families × H1/H2/H5 ± S-GEO) reproduce the published strict NLL within 2.2e-16 through the unchanged evaluator (`src/unified_benchmark/evaluation.py`).
- **Configuration hashes.** These match the Exp 8 and Exp 9 configurations. The documented pre-amendment MLR-H1 hash is accepted, as in the Exp 8 `code_changes.md` §4.

**Training code.** It is imported unchanged:
- `run_xgb_fold` and `run_mlr_fold` from `scripts/spatial_experiment8/run_training.py`;
- `fold_neural` from `scripts/unified_spatial_experiment9/run_worker.py`.

So hyperparameters and preprocessing are identical by construction.

**Evaluator.** The same evaluator scores baseline and +T.

## 4. Inner-CV preprocessing fitted on the inner-training partition only

**Verified by code reading; documented in the registration (`preprocessing_scope`).**
- **XGB.** The inner boosters use raw float32 inputs. There is no learned preprocessing, and NaN is handled natively, so nothing can leak across inner folds.
- **MLR.** C = 10 is fixed (Exp 8 selected C), and there is no inner CV. The `SpatialPreprocessor` (mean imputation, missing indicators, standardisation) is fitted on the outer-training rows only.
- **MLP/LSTM.** No inner CV (candidate F is fixed). Early stopping uses 10% stopping matches drawn from the outer-training matches. The preprocessor is fitted on all outer-training rows, which include the stopping matches.
  - This is the inherited Experiment 9 convention.
  - It is applied identically to the baseline and the +T model, and no outer-validation row is involved.
  - *Inference:* its effect on the comparison is a shared, negligible optimism in the stopping criterion, not a bias in Δ.

## 5. Missing versus zero gaps in every family; masks, START indicators and dimensions

**Verified by tests 13–15, the feature cards and the gate 2 smoke metadata.**

**Missing gap** (lag i points at START):
- `t_gap_lag{i}_log` = NaN.
- This happens exactly where H_w holds START at lag i. START ⟺ missing is tested on all 690,147 rows.
- Missing counts for lags 1–4: 568 / 1,174 / 1,771 / 2,376.

**Zero gap** (Δτ = 0):
- `t_gap_lag{i}_log` = 0 and `t_gap_lag{i}_zero` = 1.
- The lag-1 share is 6.0% (41,385 rows).
- The zero indicator is 0 when the gap is missing.
- So the pair (log, zero indicator) separates all three states: missing, zero and positive.

**Per family:**
- **XGB.** NaN is passed natively, so the missing direction is learned. Dimensions: H5+T = 79 + 14 = 93; H5+S+T = 79 + 40 + 14 = 133 (verified in the smoke metadata).
- **MLR, MLP, LSTM.**
  - The `SpatialPreprocessor` adds a missing indicator for each column with any missing value in training. For the temporal block these are the 4 `t_gap_lag{i}_log` columns.
  - It mean-imputes, then standardises, so a missing value becomes 0 after standardisation.
  - The missing indicator of lag i is exactly collinear with the START one-hot at history position t−i.
  - This is harmless: MLR is L2-regularised, the network weights are regularised by early stopping, and the predictions are unaffected by the redundancy.
- **LSTM.** Temporal features enter by late fusion, `u_t = [h_t; φ(𝐬_t); φ(𝐭_t)]`. The START token inside the encoder carries the sequence-start information as before.
- The exact design widths are recorded per fold in each checkpoint's `meta.json` (`preprocessor` / `n_features`).

## 6. Bootstrap p-value, Holm, equivalence and limits of inference

**Decision, registered.**
- **Paired match bootstrap.** 304 matches, B = 1,000, seed 7. The multiplicities are identical for baseline and +T.
- **p-value.** p = min(1, 2·min((1 + #{d_b ≤ 0})/(B + 1), (1 + #{d_b ≥ 0})/(B + 1))). The smallest attainable p is 2/1001 ≈ 0.002.
- **Holm.** Step-down over the 8 confirmatory p-values. It is computed **only after 10C**, once all 8 exist.
  - The pilot reports the raw p and the Bonferroni bound min(1, 8p), which is ≥ the Holm-adjusted p.
  - So a pilot "significant" under Bonferroni stays significant under Holm. The converse does not hold.
- **Improvement.** Holm p < 0.05 and Δ > 0.
- **Practically relevant improvement.** In addition, the 95% CI lower bound is > δ = 0.002 nats.
- **Equivalence (TOST-style).** The 90% CI lies inside (−δ, +δ).
- **Otherwise inconclusive.** Failing to establish an improvement is **not** evidence of equivalence.
- **Limits of inference.**
  - The inference is conditional on the 5 fitted outer-fold models.
  - Training-set variability and the dependence created by overlapping CV training sets are not represented.
  - The intervals therefore describe evaluation uncertainty over matches, not over re-training.
  - For neural families, seed variability is reported separately (item 8).

## 7. T-MARKOV respects the aligned design

**Decision, registered.**
- H1 has no gap in any other family (T_1 = T-CLOCK only), so T-MARKOV H1 uses the clock state q = `t_in_stoppage` only.
- H2 and H5 use q = bin(Δτ_{t,1}) with the bins {0}, (0,1], (1,3], (3,10] and > 10 s.
- T-MARKOV is exploratory and is not in the confirmatory family.

## 8. Neural seed comparisons

**Decision.**
- **Seeds.** Each seed is derived from the **base** configuration name, so H5+S+T replicate r and H5+S-GEO replicate r share the seed integer (verified: smoke seeds equal the stored baseline seeds).
- **Matched, not identical.** The first-layer width differs, so initial weights cannot be identical.
- **Clarification for 10C** (the neural cells are not in the pilot; it is written down before any neural +T training):
  - The confirmatory Δ for MLP/LSTM uses replicate 0, the stored primary baseline paired with +T replicate 0.
  - Replicates 1 and 2 are a descriptive seed-sensitivity analysis. It reports Δ_r for each matched pair r ∈ {0,1,2}, their mean and range, and the Δ of seed-averaged probabilities.
  - The registration file is not edited (its hash is recorded in every checkpoint). This clarification is to be confirmed when 10C is approved.

## 9. Ordered stages

**Verified by execution order:**
1. **10A.** Feature build, feature cards, the 18 pre-training tests, registration frozen.
2. **Gate 1.** Input and compatibility verification.
3. **Gate 2.** Smoke fits (all 4 families; not results).
4. **Gate 3.** Baseline reproduction.
5. **10B pilot.** Launched only after gate 3 passes.
6. **10C.** Requires separate approval.

## 10. Remaining inconsistencies corrected

**Verified.**
- **YAML parse error.** An unquoted `|` in the stage label made the registration invalid. It was quoted before any training.
- **LSTM design.** The review proposed per-step gap inputs. The registration amends this, before training, to late fusion: the same encoder as the baseline and the same information.
- **MLR solver.** The solver is pinned to the stored-baseline solver (L-BFGS) for every MLR cell. Newton was used only for the H2/H2+S-GEO baselines; Exp 8 `code_changes.md` measured Newton versus L-BFGS on MLR|H5 fold 0: ΔLL = −4.0e-7 and max |Δp| = 8.4e-4.
- **MLR non-convergence.** The stored MLR|H1+S-GEO (1/5 folds) and MLR|H5+S-GEO (0/5) baselines hit 3,000 L-BFGS iterations. The Exp 9 limitations record a Newton polish effect of ≤ 2e-6 nats. For the 10C C2(MLR) comparison, this is a documented limitation; an S+T fit with the same cap may also stop early.
- **Pytest marks.** Unregistered pytest marks were removed.

## 11. Temporal features may encode annotation conventions

**Verified evidence** (review `temporal_data_audit.md`):
- Some class pairs have structural zero gaps, for example Ball Recovery → Carry (100% of 22,455 rows) and Dribble → Carry (100% of 5,240).
- The (previous, current) class pair explains **45.4%** of the variance of log(1 + Δτ_{t,1}).

**Interpretation (inference).**
- Part of what gap features carry is how StatsBomb annotators segment and timestamp actions, for example companion records opening where the previous action closes.
- A positive Δ_T shows that the timestamps carry predictive information under this data-generating process.
- It is **not** evidence that a model represents physical football dynamics, and it may not transfer to data with different annotation practice.
- The pilot's descriptive split by lag-1 gap bin (`pilot/pilot_subgroup_delta_descriptive.csv`) shows where any gain is located. It does not identify the cause.

## 12. Lag-drop study

**Verified.**
- The lag-drop study (removing gap lags one at a time) is **not** in the registered matrix. Only E3 (T-CLOCK versus T-GAP) and the design C probe are.
- It is **deferred**. It would require a new registration, and no lag-drop result will be presented from Experiment 10.
