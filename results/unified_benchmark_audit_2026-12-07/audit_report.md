# Audit report — unified next-event benchmark

Task `actions15_360current_v1`; Tier B development data (304 matches, 690,147 rows); experiment
2's 5 match-grouped outer folds; nested leave-one-inner-fold-out tuning. The 83 final-test matches
were not used. Evidence labels: **[verified]** means checked by a script whose output is saved
under this directory; **[inferred]** means reasoned from verified facts but not tested
separately; **[unknown]** means not established.

## 1. Verdict

**PASS WITH LIMITATIONS.** Each acceptance criterion is answered in §9.

The limitations that matter for interpretation are:

1. The primary RF result is strict +∞. Its finite variants are labelled diagnostics.
2. Tuning budgets and refit protocols are inherited per family and are not equalised (§7).
3. All numbers are development-set out-of-fold estimates. Choosing *between* families on these
   numbers is itself a selection step (`limitations.md`).

## 2. Task, data and rows

- **[verified]** Canonical task: 15 classes in the order fixed by
  `configs/actions15_360current_v1.yaml` (identical to `registry.CLASSES`, Shot = id 5).
  Companions K1–K3 are removed and K4 is inactive. Protocol B applies (the current event has a
  usable 360 snapshot). Events are ordered by StatsBomb `index`. Period 5 is excluded, and no
  target crosses a period.
- **[verified]** Row counts (`dataset_reconciliation.md`, `tables/row_count_reconciliation.csv`),
  all rebuilt from raw: 1,123,707 raw Tier B records. scenarioD15 has 799,951 observations,
  799,309 transitions and 701,144 evaluation rows. actions15 has 782,377 observations, 781,735
  transitions, 690,672 observations with a usable current snapshot, and **690,147 rows**.
- **[verified]** 701,144 − 690,147 = 10,997 = 10,916 rows whose current event is a companion
  (K2 9,397; K1 973; K3 546) + 81 rows whose only successor was a companion. No row is gained.
  On the 690,147 shared rows, the target event changes in 15,538 rows and the target class in
  15,491. The two tasks are not comparable row by row.
- **[verified]** Target alignment: ids are unique, `index` strictly increases, the target is the
  next canonical observation, and no period-5 or cross-period target occurs. 46,091 equal
  timestamps are resolved by `index`, and decreasing timestamps do not occur. 41.3 % of rows skip
  at least one raw record (mostly `Ball Receipt*`).
- **[verified]** The canonical evaluation manifest (`canonical_evaluation_manifest.parquet`)
  fixes the rows, their order, their fold, the target and the window, with SHA-256 hashes. Every
  prediction file is aligned to it by event id before evaluation.

## 3. Features and naming

- **[verified]** `H<w> = (e_{t−w+1}, …, e_t)`, with `<START>` padding before the period start.
  Only event types are used. The historical "F0" uses one observed event, so it is renamed
  **H1**. FREQ uses none (`feature_definitions.md`, `feature_naming_mapping.csv`, 22 mappings).
- **[verified]** All windows are slices of one stored array, and the manifest windows were
  rechecked independently: lags equal earlier observations and `<START>` sits exactly before the
  sequence start. Every stored historical model re-predicts bit-identically from the registry
  windows (18/18, `tables/feature_equivalence_verification.csv`).

## 4. Model families and the experiment matrix

The 8 families × 3 windows (FREQ has no window) give 22 primary configurations, **all evaluated**
(`experiment_matrix.csv`).

| Status | Configurations |
|---|---|
| re-used historical predictions, bit-identically re-verified | XGB H1/H2/H5, MLP H5, LSTM H5, RF H5 |
| re-run in the unified code, identical to the historical values | FREQ, Markov H1, MLR H1, MLR H5 |
| re-run with a documented rule difference | Markov H2 (`<START>` as a context symbol; the historical back-off rule is kept as the variant `MARKOV\|H2 historical rule`) |
| new | Markov H5, MLR H2, MLP H1/H2, LSTM H1/H2, RF H1/H2, NB H1/H2/H5 |

The labelled variants and diagnostics (non-primary) are:

- RF seed replicates 1 and 2 for H1, H2 and H5; MLP and LSTM seed replicates;
- RF remedies (mix_uniform, mix_prior, leaf_dirichlet, leaf_laplace) for H1, H2 and H5;
- RF `reselect_mix1e-6` for H1, H2 and H5;
- the historical Markov H2 rule.

All of them are in `tables/all_configurations_metrics.csv`.

## 5. Mathematical verification (`mathematical_verification.md` V1–V10)

| Claim | Status |
|---|---|
| Aggregating identical (window, target) rows into weighted cells leaves every objective unchanged | [verified] numerically |
| sklearn 1.9 `LogisticRegression` minimises the **multinomial** objective `(1/N)Σ −ln softmax + ‖W‖²/(2CN)`, with an unpenalised intercept | [verified] independent gradient 2.1e-13 (H1), 3.0e-12 (H2), 4.2e-15 (H5) |
| On H1, MLR is saturated and its MLE is the transition matrix; zero counts have no finite MLE | [verified] C sweep: deviation ∝ 1/C (5.8e-3 → 1.7e-6 for C = 1…1e4); non-convergent from 1e5 |
| Additive smoothing = posterior mean under a Dirichlet prior; NB on H1 = a first-order chain | [verified] NB H1 vs Markov H1: ΔLL 4.6e-9, identical argmax |
| RF probabilities are averages of leaf frequencies and can be exactly 0 | [verified] 2,414 zero entries in RF H5 |
| Strict log loss is proper; clipping is not a probability evaluation | [verified] (literature + clipping sensitivity) |
| The cluster bootstrap handles +∞ replicates explicitly | [verified] unit tests |
| No leakage by construction | [verified] independent audit (§8) |

## 6. Specific questions

### 6.1 Logistic regression: binary, multinomial or one-vs-rest? [verified]

It is **multinomial (softmax)**, fitted with `newton-cholesky`. One-vs-rest gives sigmoid sums of
0.729–1.812 on H2 before normalisation. Its normalised log loss is 1.114465, against 1.114233 for
the multinomial model, with a maximum probability difference of 0.226, so it is a different model.
The multinomial model is the mathematically appropriate choice for one categorical outcome. The
identity "logistic_F0 = markov1" is real but specific to H1 (saturation). On H2/H5 the model is
additive in the lags and cannot represent interactions; it trails XGBoost by 0.045 and 0.051
nats (`logistic_regression_investigation.md`).

### 6.2 Log loss, cross-entropy, likelihood [verified]

For one-hot targets, log loss = cross-entropy = mean negative log-likelihood (nats), and the total
conditional test log-likelihood is −N × log loss. All configurations use the identical 690,147
rows. Comparing mean log loss is therefore the same as comparing held-out conditional
log-likelihood, and the paired differences are exact differences of total log-likelihood divided
by N. Strict +∞ is reported where it occurs. The clipped value (ε = 2.2e-16) is a labelled
sensitivity number (`log_loss_and_likelihood.md`).

### 6.3 Random forest +∞ [verified]

See `random_forest_zero_probability_audit.md`.

- **Cause.** In fold 2, two rows get p(true) = 0: a Shot after `<START>×4, Pass` (an extra-time
  kick-off) and a Dribble.
- **Smoothing the selected forest** removes the +∞ but leaves RF H5 0.020 nats behind XGBoost.
  Tuned in inner CV, the smoothing always goes to the grid's lower edge. This is structural:
  forests selected by strict inner loss have no inner zeros.
- **Root cause of the gap.** Strict inner selection gives +∞ to every deep forest. On H1 only the
  depth-8 candidate is finite.
- **Diagnostic.** With λ = 10⁻⁶ fixed a priori and the candidate re-selected in inner CV, RF H5
  reaches 1.052679: +0.00083 vs XGB (CI 0.00056 to 0.00110) and ≈ MLP (CI −0.00039 to 0.00038).
  RF H1 reaches 1.158641 and RF H2 1.068051, both within 0.0002 of Markov. The selections are
  identical for every λ ≤ 10⁻⁴ (inner data only).
- **Correction.** This corrects an earlier draft of the RF audit (§10, defect 9).

### 6.4 Naive Bayes [verified]

Categorical NB with Lidstone α tuned in inner CV (`naive_bayes_investigation.md`). NB H1 equals
Markov H1. NB H2 (1.190) and NB H5 (1.281) are the worst windowed models, because counting
dependent lags as independent makes them over-confident (H5: confidence 0.693 vs accuracy 0.590,
ECE 0.110). Their highest macro-F1 (0.154) is a by-product of that over-confidence. NB is a valid
reference family but not a candidate model.

## 7. Results and statistics

Main table: `model_comparison.csv` (strict LL in `executive_summary.md`). The paired match-level
bootstrap uses 1,000 replicates with seed 7 (`statistical_comparison.csv`).

| Comparison (strict LL) | Δ (nats) | 95 % CI | Reading |
|---|---:|---|---|
| H2 − H1, every flexible family | −0.090 to −0.105 | excludes 0 | large, certain |
| H5 − H2: XGB / MLP / LSTM | −0.0158 / −0.0164 / −0.0173 | exclude 0 | clear |
| H5 − H2: Markov | −0.00092 | (−0.0017, −0.0002) | small, but certain; sparse contexts |
| LSTM H5 − XGB H5 | −0.00038 | (−0.00069, −0.00009) | detectable, practically negligible; 4/5 folds |
| MLP H5 − XGB H5 | +0.00082 | (0.00052, 0.00114) | detectable, negligible |
| LSTM H5 − MLP H5 | −0.00120 | (−0.00153, −0.00090) | detectable, small |
| Markov H5 − XGB H5 | +0.0151 | (0.0143, 0.0158) | clear |
| MLR H5 − XGB H5 | +0.0511 | (0.0498, 0.0525) | clear |
| Markov / MLR / NB H1 − XGB H1 | ≤ 3.3e-6 | include 0 | identical models |
| MLP / LSTM H1 − Markov H1 | +0.00054 / +0.00068 | exclude 0 | neural nets slightly worse on H1 |
| RF H5 reselect − MLP H5 | +0.000009 | (−0.00039, 0.00038) | no difference |

Calibration (`tables/calibration_summary.csv`, `figures/fig6`): Markov, XGB, MLP and LSTM all have
top-label ECE ≤ 0.0044. MLR H2/H5 have ECE ≈ 0.03, and the primary RF is under-confident
(−0.018 on H1 and H5). NB H2/H5 are over-confident (ECE 0.096 and 0.110).

**Protocol differences inherited and not equalised [verified, documented].**

| Family | Candidates | Refit protocol |
|---|---|---|
| XGB | 20 random | refits on 100 % with inner early stopping |
| MLP / LSTM | 8 | train on 90 % of matches (10 % stopping subset) |
| RF | 8 | strict selection (see §6.3) |
| Markov / NB / MLR | one-dimensional grids | — |

Differences of ≤ 0.001 nats between XGB, MLP and LSTM must not be read as a ranking of the
families. They are within what these protocol differences could produce [inferred].

## 8. Second independent audit (reviewer perspective)

`scripts/unified_benchmark/independent_audit.py` is written independently of
`src/unified_benchmark/evaluation.py`, and its output is `audit/independent_audit.csv`. Each item
below was actively searched for.

| Concern | What was checked | Result |
|---|---|---|
| Data leakage | final-test ids absent; folds equal the experiment-2 file; train/validation disjoint; every recorded fit (MLP/LSTM/RF H1/H2, inner and outer) used exactly the allowed matches; outer fold never used for selection (fast-model selections = argmin of the inner loss) | see §11 |
| Misaligned targets | target ≠ current event; lags equal earlier observations; `<START>` positions | see §11 |
| Class ordering | config = registry = manifest names; every prediction file read with explicit column names | see §11 |
| Different evaluation populations | every configuration aligned to the 690,147-row manifest; any mismatch fails | see §11 |
| Different training populations | per-fold training/validation row counts recorded; all families use the same rows (Protocol B) | see §11 |
| Probability normalisation | finite, ≥ 0, rows sum to 1 (1e-9) for all 61 prediction sets | see §11 |
| Hidden numerical errors | strict/clipped LL, Brier, accuracy, F1, AP recomputed with sklearn/numpy for all 61 sets; bootstrap re-implemented with its own RNG | see §11 |
| Unfair hyperparameter selection | grid edges listed (`hyperparameters.csv`); RF strict-selection bias found and documented (§6.3) | finding |
| Misleading statistical conclusions | tiny differences labelled negligible; post-hoc diagnostics labelled; bootstrap conditional on fitted models (`limitations.md`) | addressed |
| Incorrect terminology | F0 → H1; "log loss" = mean NLL in nats; "clipped" always labelled | corrected |
| Non-reproducible results | seeds, hashes and commands in `reproducibility_manifest.json`; 77/77 historical values reproduced | see §11 |

## 9. Acceptance criteria

| Criterion | Status |
|---|---|
| Canonical task precisely defined | yes (§2) |
| All row-count differences explained | yes (§2) |
| 15-class taxonomy verified | yes (§2, §8) |
| H1/H2/H5 defined and consistently named | yes (§3) |
| Families and feature configurations separated | yes (§4) |
| All combinations evaluated or flagged | yes: 22/22 evaluated |
| MLR verified mathematically and programmatically | yes (§6.1) |
| Log loss ↔ conditional log-likelihood established | yes (§6.2) |
| All metrics independently verified | yes (§8, §11) |
| RF +∞ explained and investigated | yes (§6.3) |
| NB evaluated as a separate family | yes (§6.4) |
| Identical observations and folds for all primary models | yes (§8) |
| Probability columns aligned | yes (§8) |
| Primary results reproducible | yes (§11) |
| Errors and corrections documented | yes (§10, `code_changes.md`) |
| Regression tests pass; full suite executed | §11 |
| Final test untouched; historical experiments preserved | §11 |
| Final comparison table scientifically defensible | yes, with the stated limitations |
| Professor report and student study guide complete | `report/main.pdf`, `study_guide/` |

## 10. Errors and concerns

**Confirmed errors in historical work:** none in the computations. All 77 reported values were
reproduced from the stored predictions.

**Confirmed issues in historical work** (documentation and naming, not computation):

1. "F0" was misleading: it uses one observed event. It is renamed H1.
2. Historical `markov2` treats the sequence start by back-off rather than by a `<START>` context.
   This is reproduced exactly; the unified rule is 0.00023 better (CI excludes 0).
3. The 799,951 / 799,309 / 701,144 / 690,147 counts referred to different objects without
   labels. They are now reconciled.
4. The primary RF protocol selects by strict inner log loss, which systematically excludes deep
   forests. This is a methodological weakness, not a computational error. Experiment 7 reported
   +∞ correctly.

**Potential concerns (not errors):**

- tuning budgets differ between families;
- 3 of 5 XGB H5 folds select at a grid edge;
- the Markov H5 back-off is simple (minimum count 20, no interpolation);
- MLP/LSTM H1 are 0.0005–0.0007 worse than the saturated model [inferred cause: 90 % training
  data and early stopping].

**Errors in the new audit code and documents:** 11 errors, all found and fixed
(`code_changes.md`), including 2 over-strict checks in the independent audit itself (defects 10–11). Defect 9 was a wrong scientific conclusion in an earlier draft of the RF
audit, and it has been corrected.

## 11. Integrity, tests and independent audit

All values below come from runs on 2026-12-08.

- **Independent audit** (`audit/independent_audit.csv`; log
  `data/interim/unified_benchmark_audit/logs/independent_audit_final.log`): **457 checks, 0 failed.**
  The checks cover:
  - all metrics of all 61 prediction sets (primary and variants), recomputed with sklearn/numpy;
  - probability validity;
  - manifest structure, class order, and fold identity with the experiment-2 file;
  - 1,050 recorded fits (inner and outer, MLP/LSTM/RF H1/H2), each using exactly the allowed matches;
  - fast-model selections equal to the argmin of the inner loss;
  - three bootstrap intervals re-implemented with an independent RNG (agreement ≤ 1e-4);
  - integrity of historical results, data, configurations and raw files.

  Two checks were themselves defective on the first run and were fixed (`code_changes.md`,
  defects 10–11). No result changed.
- **Full test suite** (`test_results.txt`): **736 passed, 0 failed** (416 s). These are the 708
  pre-audit tests plus 28 new tests; the pre-audit baseline was 708 passed.
- **Repository snapshots** (`pre_audit/`, `post_audit/`, SHA-256):
  - historical result directories, `data/` files and all 12 pre-existing configuration files are
    unchanged;
  - development raw files show 0 mismatches;
  - the only addition is this audit's new `configs/unified_benchmark_audit_v1.yaml`.
- **Git:**
  - HEAD is still `ec6785b` and 0 tracked files are modified;
  - every audit file is new and untracked (`configs/unified_benchmark_audit_v1.yaml`,
    `src/unified_benchmark/`, `scripts/unified_benchmark/`, three `tests/test_unified_benchmark_*.py`
    files, this directory);
  - large artefacts are in git-ignored `data/interim/unified_benchmark_audit/`;
  - **nothing was committed or pushed.**
- **Final test:** the 83 final-test match ids are read only, to assert absence from the manifest
  (PASS). No final-test event, prediction or metric was loaded.
- **Historical experiments 1–7:** their code paths, datasets, configurations and results are
  unchanged. Historical prediction files were read in place.
