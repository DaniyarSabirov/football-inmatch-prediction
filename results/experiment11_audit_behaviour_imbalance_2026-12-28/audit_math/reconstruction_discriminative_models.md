# Independent reconstruction of the discriminative model families (MLR, RF, XGB, MLP, LSTM)

Audit date: 2026-12-28. Task: `actions15_360current_v1`, K = 15, class ids 0-based (c = id + 1).
Scope: multinomial logistic regression (MLR), random forest (RF-orig, RF-mix and the unified-benchmark
remedies), XGBoost (XGB), MLP, LSTM / LSTM-fusion / FusionHead.

**Method.** I reconstructed everything from source code and configuration files only. I did not read
`docs/`, `reports/` or `results/**/*.md`, and I loaded no raw, development or final-test data.
Toy numerical checks were run with `.venv/bin/python` (scikit-learn 1.9.0, torch 2.15.0,
xgboost 3.1.3, numpy 2.4.6) from scratch scripts outside the repository
(`check_objectives.py`, `check_xgb.py` in a temporary directory outside the repository).

**Evidence labels.** Every statement is one of: **verified** (read in code and/or checked
numerically), **inferred** (follows from the code, not executed on project data) or **unknown**
(needs run artefacts that I did not inspect).

**Notation.** The window is H_t^{(w)} = (e_{t-w+1}, …, e_t), where w counts the current event.
<START> has id 15. φ_w is the position-specific one-hot encoding: 15 columns for e_t and 16 for
each lag, so H1 = 15, H2 = 31 and H5 = 79 columns. s_t is the spatial block (S-GEO etc.) and
T_w is the temporal block. N_tr is the number of training rows of a fit.

---------------------------------------------------------------------------------------------------

## 0. Shared infrastructure

| Item | Where | Finding |
|---|---|---|
| History window | `src/sequence_models/event_history.py:54-79` `history_ids` | Built from StatsBomb-ordered canonical sequences (seq_pos). Lags before the sequence start are PAD = 15, and e_t is never PAD. **verified** |
| One-hot encoding | `event_history.py:82-99` `encode` | float32 blocks: e_t over 15 classes, each lag over 16 symbols. Nothing is fitted (fixed vocabulary). **verified** |
| Cell aggregation | `event_history.py:139-153` `aggregate_cells` | Unique (window, target) cells with integer counts. Used as frequency weights for MLR (unified/6A) and XGB (exp 5/5B), and to evaluate each unique window once at prediction time. **verified** |
| Rows / folds | `src/unified_benchmark/data.py:52-85` `load_inputs` | Tier B, 5 match-grouped `scenarioD15` folds. Final-test ids are asserted absent. Inner CV is leave-one-inner-fold-out over the 4 outer-training folds in every family that has inner CV. **verified** |
| Evaluator | `src/unified_benchmark/evaluation.py:41-125` | Strict NLL (+inf on a zero true-class probability). Clipped NLL is −log clip(p_y, ε, 1−ε) with ε = 2.22e-16 and no renormalisation. `n_true_class_zero` and `n_zero_entries` are reported. `clip_renormalize` (l.78) exists for sensitivity tables only. **verified** |
| Stored precision | `src/unified_spatial_experiment9/common.py:180` (`write_ckpt` casts to float64). Exp 8: `scripts/spatial_experiment8/run_training.py:79`. Unified benchmark: `trainers.py:410` (softmax64 output) | All saved out-of-fold matrices are float64. **verified** |

---------------------------------------------------------------------------------------------------

## 1. Multinomial logistic regression (MLR)

There are three implementations.

| Code path | Used by | Solver |
|---|---|---|
| `src/sequence_models/logistic.py:64-66` `MultinomialLogisticModel` | canonical baselines `logistic_F0` (historical), `canonical_baselines.py:111-117` | sklearn lbfgs, tol 1e-8, max_iter 10000, C grid 1e-4…1e3 (`configs/canonical_baselines_v1.yaml`) |
| `src/sequence_models/logistic_h5_experiment.py:144-205` `SolverLogisticModel` / `MLRH5Model` | exp 6A MLR-H5 (historical) | sklearn newton-cholesky, tol 1e-10, max_iter 500, C grid 0.01…100 with edge extension to 1e-4 / 1e4 (`configs/logistic_h5_experiment6a_v1.yaml`) |
| `src/unified_benchmark/fast_models.py:148-173` `MLR` | unified benchmark MLR\|H1/H2/H5 | sklearn newton-cholesky, `l1_ratio=0.0`, tol 1e-10, max_iter 500, C grid {1e-4,…,1e4} (9 values) (`configs/unified_benchmark_audit_v1.yaml:30-34`) |
| `src/spatial_experiment8/models.py:222-287` `LBFGSMLR` | exp 8 primary (H-only and +S), exp 9 (`reuse_experiment8`), exp 10 (+T) | own scipy L-BFGS-B: a float32 phase, then a float64 L-BFGS-B or exact damped-Newton polish (`newton_polish`, l.192-219). C = 10 fixed (`configs/spatial_features_experiment8_v1.yaml:82`); tuning arm C ∈ {1, 10, 100} |

### 1.1 Input and preprocessing

- **H-only:** z = W φ_w(H_t) + b. There is no scaling, because the input is one-hot. Each one-hot block
  sums to 1, so the blocks are collinear with the intercept. The L2 term on W makes the problem
  strictly convex in W, and the probabilities are unique. **verified**
- **+S / +T (exp 8/9/10):** `SpatialPreprocessor` (`spatial_experiment8/models.py:63-113`) builds the
  design `mlr_design` = [φ_w(H), Z(s)] (l.116-120). For each numeric column:
  - mean and std come from `nanmean` / `nanstd` of the **rows passed to `fit`**;
  - missing values are imputed with the mean, so they become 0 after scaling;
  - std < 1e-12 is replaced by 1;
  - an indicator column `missing(c)` is added only if the column is missing on some but not all of
    those rows (l.80).

  Categorical zones (`actor_pitch_third` with 3 levels, `actor_pitch_zone` with 9) are one-hot over
  their fixed levels. A NaN zone raises an error.
- **Which rows fit the preprocessor:** `run_training.py:189-196` `fit_mlr` fits on `S[idx]`, where idx
  is the outer-training rows for the outer refit (l.241) and the inner-training rows for each inner fit
  of the tuning arm (l.224). This is correct: no validation rows are used. **verified**
- **Temporal columns (exp 10):** `scripts/temporal_experiment10/run_worker.py:197-213`. Temporal columns
  are appended to the same continuous block and pass through the same preprocessor:
  - a binary column such as `t_period_2` is standardised as if it were numeric;
  - `t_gap_lag{i}_log` is NaN exactly where H_w holds <START>, so it gets an indicator;
  - `t_gap_lag{i}_zero` is 0 when the gap is missing (`temporal_experiment10/features.py:108-117`).

  **verified**

### 1.2 Probability construction

The model is a genuine multinomial softmax: p_k = exp(z_k) / Σ_j exp(z_j).
- sklearn ≥ 1.8 always fits multinomial for K > 2 with lbfgs and newton-cholesky. `multi_class` is
  not used.
- `LBFGSMLR.predict_proba` computes `softmax64` in float64 (`models.py:286-287`).
- An absent training class gets `absent_class_floor` = 1e-9 and the row is renormalised, in
  `logistic.py:103-111` and 6A only. The unified `fast_models.MLR` and `LBFGSMLR` raise an error
  instead (`fast_models.py:161`, `models.py:255`).

**verified**

### 1.3 Exact objective (verified numerically)

sklearn 1.9 `_logistic.py:474, 580-626` sets `sw_sum = Σ_i w_i` and `l2_reg_strength = 1/(C·sw_sum)`.
The intercept is not penalised. The objective is

F(W,b) = (1/S) Σ_i w_i·CE_i(W,b) + ‖W‖_F² / (2·C·S),   S = Σ_i w_i,

which equals (1/(C·S)) · [ C·Σ_i w_i CE_i + ½‖W‖_F² ]. It is therefore the textbook "sum-loss" form
λ/2‖W‖² + Σ CE with λ = 1/C, up to a positive constant, and has the same minimiser.

Toy check (`check_objectives.py`): I compared against my own BFGS minimisation of the formula above.
For lbfgs and newton-cholesky, C ∈ {0.01, 1}, and uniform or integer sample weights, F agreed to 10
digits and max |Δp| ≤ 6.4e-8. With C = 1e-8, coef ≈ 2e-7 and softmax(b) equals the class frequencies
to 4e-9, which confirms that the intercept is unpenalised. `LBFGSMLR` implements the same F
(`models.py:123-138`), with a mean over rows and ‖W‖²/(2Cn). **verified**

- **Cell weights:** w_i is the count of identical (window, target) rows, so S = N_tr and the cell fit is
  exactly the row-level objective. These are frequency weights, **not class weights**. **verified**
- **class_weight:** never passed. It is left at its default of None in every constructor:
  - `fast_models.py:155`;
  - `logistic.py:65`;
  - `logistic_h5_experiment.py:145`;
  - 6A asserts `class_weight is None` (`scripts/run_logistic_h5_experiment6a.py:259`).

  **verified**

### 1.4 Hyperparameters and selection

- **Unified benchmark** (`fast_models.py:193-250` `nested_cv`): for each outer fold and each C, fit on
  3 inner folds, score the held inner fold, and pool the strict NLL over the 4 inner folds. The chosen
  C is `argmin(round(score, 12), grid index)`, so ties go to the smaller C. The model is refit on all
  outer-training rows with the chosen C and predicts the outer fold once. The full grid is always
  evaluated (`stop_rule=False`). Edge choices are recorded (`at_grid_edge`). **verified**
- **6A:** `select_C` (`logistic_h5_experiment.py:249-270`) uses the same rule plus a pre-declared edge
  extension, with ties to the smaller C. `check_fit` (l.324-328) **raises** on non-convergence or a
  gradient-check failure.
- **Exp 8/9/10:** C = 10 fixed, with no inner CV. The config comment (l.79-81) justifies this from the
  unified-benchmark selections. The tuning-sensitivity arm uses inner CV over {1, 10, 100} with a warm
  start along the ascending-C path. The warm start changes only the optimisation path; the problem is
  convex (`run_training.py:213-234`).
- **Convergence:**
  - unified `fast_models.MLR` records `converged` (n_iter < max_iter and no ConvergenceWarning) but does
    **not** stop the run;
  - `LBFGSMLR` records `converged = max|∇F|₆₄ ≤ 1e-6`. A non-converged refit is **only logged**
    (`run_training.py:244-245`) and its predictions are still written.

### 1.5 Zeros, clipping, precision, seeds

- **Zeros:** in exact arithmetic, a probability is 0 only if a logit gap exceeds about 745 in float64
  (exp(−745) = 5e-324; exp(−746) underflows to 0, verified). This is not reachable with finite L2-penalised
  weights on standardised or one-hot inputs (inferred). No clipping or flooring is applied to saved MLR
  probabilities, apart from the absent-class floor in the historical lbfgs and 6A code.
- **Precision:** float64 throughout. The `LBFGSMLR` phase-1 objective is float32, but the convergence
  test and the polish are float64.
- **Seeds:** none needed. The solvers are deterministic and `LBFGSMLR` initialises at θ = 0.

### 1.6 MLR\|H1 versus a first-order Markov chain

H1 MLR uses the 15 one-hot columns of e_t plus an intercept. It is saturated for P(y | e_t): every
context a has its own free logit vector z_{a,·} = W_{a,·} + b.

1. **Equivalence holds only in the C → ∞ limit with α = 0.** The unpenalised MLE of the saturated model
   is the empirical transition matrix C(a,k)/C(a), which is the Markov chain with α = 0.
   - The MLE exists (is attained) only if every (a,k) count is positive. A zero count needs
     z_{a,k} → −∞, so the infimum is not attained, while the α = 0 Markov chain gives an exact 0.
   - Toy check, 4 classes, 5000 rows, half the transitions impossible:
     max|P_MLR − P_MLE| = 2.3e-3 at C = 1, 3.1e-4 at C = 10, 5.8e-7 at C = 1e4, 1.1e-10 at C = 1e8.
     The smallest probability stays positive (2.1e-3 down to 1.0e-10).

   **verified**
2. **With finite C the two smoothers differ.** b is unpenalised and collinear with the one-hot block. For
   fixed logits z, minimising Σ_a W_{a,k}² over b_k gives b_k = mean_a z_{a,k}. So W is centred across
   the 15 contexts, and the L2 term shrinks each context's logits toward the **unweighted mean logit
   across contexts**, not toward uniform. The unified Markov chain uses Lidstone smoothing
   (C(a,k)+α)/(C(a)+Kα) (`fast_models.py:71-115`, nested α), which shrinks toward **uniform**.
   - Both shrink harder for rare contexts and rare (a,k) cells. MLR's shrinkage per context scales like
     1/(C·N_tr). Markov's scales like α/C(a).
   - The two coincide only in the limit. Any reported MLR\|H1 ≈ MARKOV\|H1 identity
     (`scripts/unified_benchmark/evaluate_all.py:100` `IDENTITY_PAIRS`) can only be approximate,
     O(shrinkage), and is largest for rare contexts and rare target classes.

   **inferred** from the objective, consistent with the toy check.
3. **The H1 window cannot contain PAD** (e_t is never <START>), so every context is observed in
   training. The "unseen category → softmax(b)" fallback of `logistic.py:29-32` never applies at H1.

---------------------------------------------------------------------------------------------------

## 2. Random forest

| Code path | Used by |
|---|---|
| `src/sequence_models/random_forest_h5_experiment.py:153-178` `make_forest`, `canonical_proba`; `REQUIRED_SHARED` l.84-86 | exp 7 RF-H5 (historical) and unified RF\|H1/H2 (`src/unified_benchmark/trainers.py:290-398`) |
| `scripts/unified_benchmark/rf_remedies.py:106-187` | unified remedies R2 to R5 (diagnostic variants) |
| `scripts/unified_benchmark/rf_reselect.py:62-122` | diagnostic "reselect_mix1e-6" |
| `src/unified_spatial_experiment9/models_rf.py:57-124`, `scripts/unified_spatial_experiment9/run_worker.py:226-297` | exp 9 RF-orig and RF-mix; λ inner-CV sensitivity arm |

### 2.1 Input

- **Exp 7 / unified:** float32 one-hot φ_w, with no scaling (`trainers.py:291`).
- **Exp 9:** `rf_design` = [φ_w, raw s_t] in float32. NaN is kept and handled by sklearn's native
  missing-value support in the splitter (`models_rf.py:31-33`). There is no imputation or
  standardisation, which a tree-based model does not need. **verified**

### 2.2 Probability

p̂_c(x) = (1/B) Σ_b p_{b,c}(x), where p_{b,c} is the weighted class fraction in the leaf reached by x
in tree b. The weights are the bootstrap multiplicities. This is plain averaging: no voting, no softmax.
- `canonical_proba` maps `classes_` onto the 15 canonical columns and evaluates with n_jobs = 1 for a
  deterministic summation order (`random_forest_h5_experiment.py:161-178`).
- In exp 9 the trees are summed manually in a fixed order over 4 chunk forests of 50 trees and
  renormalised (`models_rf.py:81-95`). **verified**

**RF-orig (unsmoothed) can be exactly 0.** A leaf with no training row of class c gives p_{b,c} = 0. If
every tree does so, then p̂_c = 0 and the strict NLL is +inf. This holds for exp 7 RF-H5, unified RF\|H1/H2
and exp 9 RF-orig. **verified** (code). The `n_true_class_zero` counts are reported by the evaluator
(**unknown** here).

### 2.3 Training objective

There is no global objective. Each tree is a CART fit on a full-size bootstrap (bootstrap=True,
max_samples=None) by **weighted Gini** impurity, with mtry = `max_features` drawn at each node.
Shared settings are enforced by `validate_shared` (l.139-143): `criterion='gini'`, `class_weight=None`,
`oob_score=False`, `min_samples_split=2`, `ccp_alpha=0`, and so on.
- Exp 7 candidates A to H (`configs/random_forest_h5_experiment7_v1.yaml`) use 200 trees,
  max_depth ∈ {8, 16, None}, min_samples_leaf ∈ {5, 20, 50} and max_features ∈ {sqrt, 0.5, 1.0}.
- Exp 9 uses the fixed candidate C: 200 trees, max_depth None, min_samples_leaf 20, sqrt.
- exp 9's RandomForestClassifier constructor (`models_rf.py:73-76`) passes no class_weight, so the
  default None applies. **verified**

### 2.4 Selection

- **Exp 7 / unified RF\|H** (`trainers.py:298-358`): pooled inner-validation **strict** NLL with +inf
  allowed. The candidate is `min((round(nll/cnt,12), ci))` (l.353-358), with ties to the lower index.
  The refit uses all outer-training matches and seeds `derive_seed(20261123, k, 0, ci, rep)` with
  rep ∈ {0, 1, 2}; replicate 0 is the primary.
  - **Consequence (verified from code):** a candidate scores +inf if a single inner row has p_y = 0.
    If every candidate is +inf, `min` returns candidate index 0 (A), so the selection is degenerate.
    `rf_reselect.py` docstring l.3-6 records that deep forests are thereby excluded. Under this rule
    the selection prefers shallow forests because they produce no zeros, not because they predict
    better.
- **Exp 9 RF-mix** (`models_rf.py:104-124`, `run_worker.py:240-243`):
  - q = (1−λ) p_RF + λ π, renormalised. π_k = (N_k + 1)/(N + K) is a **Laplace** prior from the
    outer-training rows.
  - λ ∈ {1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1} is chosen by the **out-of-bag** strict NLL of
    the outer-training rows that have at least one OOB tree, with ties to the smaller λ. OOB
    probabilities are accumulated over the trees for which a row is out of bag
    (`_generate_unsampled_indices`).
  - The sensitivity arm `fold_rf_lambda_inner_cv` (l.254-297) instead selects λ by match-grouped inner
    CV with an inner-fold π. It reuses the primary outer forest, but the stored π is the outer one.
- **Unified remedies** (`rf_remedies.py:106-187`):
  - R2: (1−λ)p + λ/K;
  - R3: (1−λ)p + λ·π_train with π = **raw** shares bincount/N (l.132, 162; no Laplace);
  - R4: per-leaf Dirichlet (c_lk + a·π_k)/(n_l + a) on bootstrap-weighted counts, a ∈ {0.01,…,10};
  - R5: Laplace with a = K.

  λ and a are chosen by the pooled strict inner NLL with ties to the smaller value.
- **rf_reselect:** λ = 1e-6 is fixed a priori, uniform mixture, and the candidate is re-selected on the
  mixed inner NLL.

### 2.5 Zeros, precision, seeds

- **RF-mix and R2 to R5** are strictly positive, because λ > 0 and π_k > 0 (all classes are present in
  training, which exp 9 asserts at `models_rf.py:79`).
- **Output is float64.**
- **Seeds:**
  - exp 7: `derive_seed(20261123, fold, inner+1|0, ci, rep)` (`trainers.py:307, 366`);
  - exp 9: `derive_seed(20261209, fold, chunk, sha256(config)[:8])` (`run_worker.py:233-234`).

  Tree building is independent of n_jobs, and prediction uses a fixed summation order. **verified**

---------------------------------------------------------------------------------------------------

## 3. XGBoost (multi:softprob)

| Code path | Used by |
|---|---|
| `src/sequence_models/xgboost_experiment.py:64-255` (exp 5); `xgboost_h2_experiment.py` (5B) | XGB\|H1, H5 (exp 5) and XGB\|H2 (exp 5B); the unified benchmark reuses these (`evaluate_all.py:47-49`) |
| `src/spatial_experiment8/models.py:291-340`, `scripts/spatial_experiment8/run_training.py:121-172` | exp 8 primary and tuning arms; exp 9 (`fold_exp8`, `run_worker.py:362-380`); exp 10 (`temporal_experiment10/run_worker.py:200-208`) |

### 3.1 Input

- **Exp 5:** one-hot φ_w on count-weighted cells, `xgb.DMatrix(x, label, weight=counts)`
  (`xgboost_experiment.py:81-85`). `subsample` = 1 is required, because row subsampling would sample
  cells rather than rows.
- **Exp 8/9/10:** row-level float32 [φ_w, raw s_t, raw T_w], with no weights (`models.py:299-303`,
  `run_training.py:143-144, 166`). NaN is XGBoost's native missing value, with a learned default
  direction. Zones enter as integer codes, not as categorical splits. There is no scaling.

**verified**

### 3.2 Probability

z_c(x) = base_c + Σ_m f_{m,c}(x), with one tree per class per round, and p = softmax(z). The saved
probabilities are `softmax64` of `output_margin=True` margins: float32 margins, then a float64 softmax
(`xgboost_experiment.py:64-68, 114-124`; `models.py:335-340`).

- **Intercept (verified, xgboost 3.1.3):** `base_score` is estimated automatically as the vector of
  class frequencies **and used directly as margins**. A toy with frequencies (0.6045, 0.296, 0.0995) gave
  margins of exactly those values, so softmax(base) ≠ class frequencies. The boosting rounds absorb this
  offset. It is not an error, but "base_score = log prior" would be an incorrect description.

### 3.3 Objective

The objective is Σ_i w_i·CE_i + Σ_{m,c} [γ·T_{m,c} + ½ λ_reg ‖w_{m,c}‖²] + α_reg‖w‖₁, minimised by
second-order boosting with shrinkage η, where:
- γ = `gamma` = 0 and α_reg = `reg_alpha` = 0 (fixed);
- λ_reg = `reg_lambda`;
- gradient g_ic = p_ic − y_ic and hessian h_ic = **2·p_ic(1−p_ic)·w_i**.

The factor 2 was verified numerically: a single-leaf tree with λ_reg = 0 and base 0 gave a leaf value
of −G/(2·Σp(1−p)), not −G/Σp(1−p).

`min_child_weight` is therefore a threshold on Σ 2p(1−p)w within a node, in hessian units, not a row
count. The loss is a **sum** (not a mean) and λ_reg is an absolute penalty. The same (λ_reg,
min_child_weight) therefore regularises relatively less on the larger outer refit than on the inner
fits.

- **Hyperparameters:**
  - exp 5/5B: 20 random candidates from max_depth {2,3,4,6,8} × η {0.05, 0.1, 0.2} ×
    min_child_weight {1, 5, 20, 100} × reg_lambda {0.1, 1, 10, 100} × colsample_bytree {0.5, 0.75, 1}
    (`configs/xgboost_experiment5_v1.yaml:33-51`), max 2000 rounds, patience 50;
  - exp 8/9/10: one fixed θ_A = {depth 6, η 0.2, mcw 20, λ 10, colsample 0.75}, max 3000 rounds,
    patience 50, `min_delta` 1e-5. Tuning arm θ_A/θ_B/θ_C.
- **Rounds / early stopping** (`xgboost_experiment.py:161-180`, `models.py:306-332`): the 4 inner
  boosters (3 inner folds for training, the held inner fold for evaluation) are trained in lockstep.
  - After each round the pooled inner-validation mlogloss is computed as XGBoost's weighted mean × rows.
  - Training stops after `patience` rounds without improvement.
  - The selected M = argmin of the pooled curve over all rounds.
  - The model is refit on **all outer-training rows with exactly M rounds**, with no rescaling for the
    larger training set.
  - The stopping data are the inner-held folds, which is the same data as the selection metric. No
    outer-validation match is involved (leakage asserts at l.211-213 and `run_training.py:139-141, 162`).

  **verified**
- **Weights:** only cell counts (exp 5/5B), plus a `scale` factor in the 5B *audit* helper
  (`xgboost_h2_experiment.py:284-287`). There is **no** class weight and no `scale_pos_weight`. **verified**

### 3.4 Zeros, precision, seeds

- **Zeros:** an exact zero in the float64 softmax needs a margin gap above ~745 (**inferred** not to
  occur). The evaluator still reports `n_zero_entries` for XGB\|H5 (`evaluate_all.py:105`); the value
  is **unknown** here. There is no clipping.
- **Precision:** XGBoost's internal mlogloss (float32, with internal clipping) drives the round
  selection, while the outer evaluation uses the float64 strict NLL. This difference is negligible
  (inferred).
- **Seeds:** 20261120 with nthread 8 (exp 5/5B) and 20261208 with nthread 6 (exp 8). CPU `hist` is
  deterministic for a fixed thread count. `colsample_bytree` uses the seed.

---------------------------------------------------------------------------------------------------

## 4. MLP

| Code path | Used by |
|---|---|
| `src/sequence_models/mlp_h5_experiment.py` | exp 6B MLP-H5 (historical) |
| `src/unified_benchmark/trainers.py:83-197` `MLPw`, `train_fit_mlp` | unified MLP\|H1/H2 (6B protocol, variable width) |
| `src/unified_spatial_experiment9/models_neural.py:57-87, 166-240` `MLPFusion`, `train` | exp 9 MLP (H, H+S, S); exp 10 MLP +T through `fold_neural` |

### 4.1 Input

- **H-only:** the first layer is computed as Σ_j E[col_j] + b₁ (`nn.Embedding` sum), which is exactly
  W₁φ_w. It is initialised U(±1/√fan_in) like `nn.Linear(fan_in, H₁)` (`mlp_h5_experiment.py:95-99`).
- **+S / +T (exp 9/10):** Z = `SpatialPreprocessor` (mean imputation, missing indicators,
  standardisation) is fitted on **S[tr], the outer-training rows, which include the early-stopping
  matches** (`scripts/unified_spatial_experiment9/run_worker.py:320`). The first layer is
  Σ emb + W_S Z + b₁ (`models_neural.py:81-87`). The preprocessor uses no outer-validation rows.
  **verified**

### 4.2 Network and probabilities

- **Layers:** h₁ = ReLU(W₁x + b₁), then [Dropout(p), Linear] per layer, with ReLU and dropout after every
  hidden layer and never on the logits (`mlp_h5_experiment.py:100-107`; `models_neural.py:75-79`).
- **Probabilities:** softmax applied once at inference. The float32 logits are converted to float64 and
  then softmax64 is applied (`trainers.py:200-209`; `mlp_h5_experiment.py:155-159`;
  `models_neural.py:150-151`).

**verified**

### 4.3 Objective and optimiser

- **Loss:** `F.cross_entropy(logits, y)` with defaults: reduction = **mean** over the mini-batch,
  `weight=None`, `label_smoothing=0`. The toy check confirmed it equals the mean of −log_softmax.
  Locations: `trainers.py:162`, `mlp_h5_experiment.py:257`, `models_neural.py:201`.
- **Optimiser:** **AdamW**, which applies decoupled weight decay θ ← θ − lr·wd·θ per step on parameters
  whose names end in "weight" (embedding, Linear weights, W_S). Biases have wd = 0. There is no L2 term
  in the loss. lr and wd come from the candidate; betas (0.9, 0.999), eps 1e-8, batch 512.
  Code: `mlp_h5_experiment.py:136-141`; `models_neural.py:119-125`.
- **Schedule and clipping:** constant learning rate, no scheduler, **no gradient clipping** (the grep
  for `clip_grad` found nothing).
- **Early stopping:**
  - stopping set = 10 % of the fit's own training **matches**: `stopping_split`
    (`mlp_h5_experiment.py:300-306`), seeded with `derive_seed(20261123, 7, fold, inner+1|0)`; exp 9
    uses `common.stopping_matches`, l.82-89, giving the same outer split;
  - the stopping metric is the strict mean NLL in float64 in eval mode;
  - `min_delta` 0, patience 5, max 60 epochs;
  - the best-epoch state is restored, and the initial state (epoch 0) is the incumbent.
- **Rows used:** the final model never trains on the stopping matches. The held inner fold (in 6B and
  unified) is never used for stopping. **verified**

### 4.4 Selection

- **6B / unified H1, H2:** 8 candidates A to H (`configs/mlp_h5_experiment6b_v1.yaml`), chosen by
  pooled inner-validation strict NLL with ties to the lower index. The refit uses 90 % of the
  outer-training matches with the matching stopping split, and 1 + 2 replicate seeds; replicate 0 is
  the primary.
- **Exp 9/10:** one fixed candidate F, hidden [128, 64], dropout 0.1, wd 1e-4, lr 1e-3. There is no
  inner CV (`configs/unified_spatial_benchmark_experiment9_v1.yaml:43`).

### 4.5 Zeros, precision, seeds

- **Training precision:** float32.
- **Saved probabilities:** float64. Because the softmax is done in float64, a float32 underflow (about a
  104-nat gap, which gives exactly 0.0 in float32 softmax; verified for a 120-nat gap) **cannot**
  happen. A float64 zero needs a gap above 745 (inferred not reachable).
- **Seeds:**
  - 6B / unified: `derive_seed(20261123, fold, inner+1|0, ci, rep)`, and per epoch
    `derive_seed(seed, 1..4, epoch)` for the permutation, dropout, numpy and python RNGs;
  - exp 9: `derive_seed(20261209, fold, rep, hash(kind|config), hash(cand))` (`run_worker.py:321-322`);
  - exp 10 uses the **base** configuration name, so +T and its baseline share seeds
    (`temporal_experiment10/run_worker.py:230`).
- **Determinism:** `use_deterministic_algorithms(True)`, CPU, 1 thread (6B) or 2 (exp 9).

---------------------------------------------------------------------------------------------------

## 5. LSTM, LSTM-fusion and FusionHead

| Code path | Used by |
|---|---|
| `src/sequence_models/lstm_h5_experiment.py:93-118, 152-161, 217-300` `LSTMH5`, `train_fit` | exp 6C LSTM-H5; unified LSTM\|H1/H2 (`trainers.py:278`, unchanged) |
| `src/unified_spatial_experiment9/models_neural.py:90-109` `LSTMFusion` | exp 9 LSTM (H, H+S); FusionHead (S only: `lstm=None`); exp 10 LSTM +T |

### 5.1 Input

The window is a (B, w, 16) one-hot tensor, oldest position first. The LSTM is stateless, with
h₀ = c₀ = 0 for every window. In fusion, u_t = [h_t ; Z(s_t) ; Z(T_t)], where Z is the same
preprocessor fitted on the outer-training rows including the stopping matches (exp 9 l.320; exp 10
config l.73-77 documents this). **verified**

### 5.2 Heads

- **6C:** z = W_out·Dropout(h_w^{(L)}) + b_out. `nn.LSTM` uses dropout = 0, so there is no
  between-layer dropout.
- **Exp 9 LSTMFusion:** z = Linear(64→15)(Dropout(ReLU(Linear(|u|→64)(u)))), where h_t is the last
  layer's output at the final step (`models_neural.py:101-109`). This is a different head from 6C: one
  extra hidden layer, so exp 9 LSTM\|H5 ≠ 6C LSTM-H5 architecturally.
- **FusionHead:** the same head applied to Z only, which is an MLP and not an LSTM.

Softmax is applied in float64 at inference. **verified**

### 5.3 Objective and optimiser

Identical to the MLP (mean CE, no weights, no label smoothing; AdamW with decay on `weight_ih_l*`,
`weight_hh_l*` and Linear weights only; no clipping). The global gradient L2 norm is recorded as a
diagnostic only (`lstm_h5_experiment.py:193-196, 272-279`; `models_neural.py:206-209`). The early
stopping rule is the same.

- **6C candidates A to H:** hidden {32, 64, 128}, layers {1, 2}, dropout {0, 0.1}, wd {0, 1e-4},
  lr {1e-3, 3e-4}.
- **Exp 9 fixed:** hidden 64, 2 layers, head 64, dropout 0.1, wd 1e-4, lr 1e-3.

### 5.4 Seeds, zeros and precision

As for the MLP.

---------------------------------------------------------------------------------------------------

## 6. Class-weighting inventory (whole `src/` and `scripts/`)

Search terms: `class_weight`, `sample_weight`, `focal`, `scale_pos_weight`, `compute_class_weight`,
`balanced`, `label_smoothing`, `pos_weight`, `WeightedRandomSampler`, `weight=` in losses and DMatrix,
`gamma`, `cost_sensitive`.

| Hit | File:line | What it is | Class weighting? | Used in a canonical benchmark run? |
|---|---|---|---|---|
| `sample_weight=w` (cell counts) | `unified_benchmark/fast_models.py:160`; `sequence_models/logistic.py:81,166`; `logistic_h5_experiment.py:160,205`; `canonical_baselines.py:114`; `f0_experiment.py:160`; `scripts/audit_experiments6a_6b.py:246` | frequency weights = multiplicities of identical rows | **No**: S = N, identical to the row-level objective | yes (MLR unified, 6A, logistic_F0) |
| `DMatrix(..., weight=w)` | `xgboost_experiment.py:85,106`; `xgboost_h2_experiment.py:287` (`w*scale`, audit helper only) | cell counts | **No** | yes (exp 5/5B), as frequency weights |
| `class_weight: None` | `random_forest_h5_experiment.py:84` (enforced); `configs/logistic_h5_experiment6a_v1.yaml` (`class_weight: null`, asserted in `scripts/run_logistic_h5_experiment6a.py:259`); `configs/random_forest_h5_experiment7_v1.yaml` | explicit absence | No | (absence enforced) |
| `f._sample_weight` | `unified_spatial_experiment9/models_rf.py:84` | sklearn bootstrap bookkeeping for OOB indices | No | exp 9 RF |
| torch `F.cross_entropy` | `trainers.py:162`; `mlp_h5_experiment.py:257`; `lstm_h5_experiment.py:267`; `models_neural.py:201` | `weight=None`, `label_smoothing=0`, mean reduction | **No** | yes |
| Cost-sensitive **decision** rules | `sequence_models/cost_sensitive.py:51-80` (`CostScheme`, `training_priors`, `miss_costs`; docstring l.35: "Approach B (cost-sensitive training) is not used"); `experiment_v2.py:369+`; `v3_experiment.py:133` `shot_cost_matrix` | post-hoc Bayes decisions with prior-based miss costs (γ = cost exponent); applied to probabilities, not to training | Not training weights | historical experiments 2 and 3 only; not part of exp 5 to 10 |
| `balanced_accuracy` | `metrics.py:82`, `evaluation_v2.py:51` | metric | No | metric only |
| focal / `scale_pos_weight` / `compute_class_weight` / `WeightedRandomSampler` / `pos_weight` / `clip_grad` | none | — | — | — |

**Conclusion (verified):**
- No discriminative benchmark run (exp 5 to 10 or the unified benchmark) uses class weighting, focal
  loss, resampling or label smoothing at training time.
- Every `sample_weight` or `weight` occurrence is a row-multiplicity (cell-count) weight that reproduces
  the unweighted row-level objective exactly.
- `src/experiment11/` and `scripts/experiment11/` (untracked) contain no weighting code at audit time.

---------------------------------------------------------------------------------------------------

## 7. Zero probabilities and float precision: summary

| Family | Exact zeros possible in the saved OOF matrix? | Mechanism | Clipping applied to saved p? |
|---|---|---|---|
| MLR (all paths) | no in practice (float64 gap > 745 needed) | softmax with L2 | none (historical lbfgs/6A: 1e-9 floor only for a class absent from training) |
| XGB | no in practice | float64 softmax of float32 margins | none |
| MLP / LSTM / fusion | no in practice | float64 softmax of float32 logits; a float32 softmax would underflow at ~104 nats, but is not used | none |
| RF-orig (exp 7, unified RF\|H, exp 9 RF-orig) | **yes** | leaf class fraction 0 in every tree | none (strict +inf by design) |
| RF-mix, R2 to R5, reselect_mix1e-6 | no (≥ λ·min π) | mixture or Dirichlet smoothing | the mixture is the smoothing |

Whether XGB\|H5, MLP\|H5, LSTM\|H5 or MLR\|H5 actually contain float64 zeros is **unknown** here. The
evaluator's `n_zero_entries` should be quoted from `zero_probability*` tables (`evaluate_all.py:107-115`).

---------------------------------------------------------------------------------------------------

## 8. Issues and classification

| # | Issue | Classification | Evidence |
|---|---|---|---|
| 1 | sklearn objective (mean weighted CE + ‖W‖²/(2C·S), intercept unpenalised) and cell-count weighting are equivalent to the row-level sum-loss C·ΣCE + ½‖W‖² | **correct and verified** | toy check; `_logistic.py:474,580` |
| 2 | **Hyperparameter transfer across training sizes.** C (MLR), reg_lambda/min_child_weight (XGB) and the round count M are absolute quantities chosen on inner fits with N_inner ≈ ¾ N_outer, then reused on the outer refit. The effective per-row regularisation is about 25 % weaker on the refit, and M is not rescaled. This is the standard convention and is applied identically to all configurations. | correct and verified (convention); interpretive caveat | `fast_models.py:234-236`; `xgboost_experiment.py:232-238`; `run_training.py:158-166` |
| 3 | **Degenerate RF selection under strict +inf.** Any inner zero makes a candidate +inf. If all candidates are +inf, `min` picks index 0 by tie-break. Selection is biased toward shallow, zero-free forests rather than better-calibrated ones. | **mathematical / methodological flaw of the selection rule** (diagnosed by `rf_reselect.py`) | `trainers.py:343-358`; `rf_reselect.py:3-6` |
| 4 | **Two different "RF prior mixtures".** Unified R3 `mix_prior`: π = raw class shares, λ by inner CV. Exp 9 RF-mix: π = Laplace (N_k+1)/(N+K), λ by **OOB**. Same name family, different estimator. | implementation inconsistency (numerically small for N ~ 4e5; definitional) | `rf_remedies.py:132,162` vs `models_rf.py:104-106` |
| 5 | Exp 9 selects λ on OOB probabilities, although exp 7's config rejected OOB as "not match-grouped; never used". OOB rows are averaged over ~37 % of the trees (noisier, more zeros, so λ is pushed upward), and OOB is not grouped by match (optimistic). The sign of the net bias is unknown. A sensitivity arm (inner-CV λ) exists. | unresolved issue (design inconsistency across experiments) | `configs/random_forest_h5_experiment7_v1.yaml` (`oob_score` comment); `models_rf.py:83-86`; `run_worker.py:254-297` |
| 6 | In the exp 9/10 neural models, the `SpatialPreprocessor` mean/std/indicator set is fitted on all outer-training rows, **including the early-stopping matches**. Exp 9's config says "fitted on the fit partition". No labels and no outer-validation data are involved; the effect is negligible. | implementation/documentation inconsistency (exp 9 config text vs code; acknowledged in exp 10 config l.73-77) | `run_worker.py:320` vs `configs/unified_spatial_benchmark_experiment9_v1.yaml:44` |
| 7 | **Convergence enforcement differs.** 6A raises on non-convergence (`check_fit`). Unified `fast_models.MLR` and exp 8/9/10 `LBFGSMLR` only record or log it and still write predictions. | implementation inconsistency; actual convergence status **unknown** without reading run metadata | `logistic_h5_experiment.py:324-328`; `fast_models.py:163-167`; `run_training.py:244-245` |
| 8 | MLR\|H1 ≡ Markov(H1) only in the limit C → ∞, α → 0 with all transitions observed. The finite-C L2 shrinks toward the cross-context mean logit, whereas Lidstone shrinks toward uniform. Any "identity" can only be approximate. | correct and verified (with this qualification) | §1.6; toy check |
| 9 | XGB `base_score` (xgboost 3.1.3) = class-frequency vector used as raw margins (not log-prior). This is absorbed by boosting. | correct (factual note) | toy check |
| 10 | XGB `min_child_weight` is in hessian units 2p(1−p)w, not rows | correct and verified | toy check |
| 11 | XGB exp 5: max_rounds 2000. The exp 8 config (l.59-60) states that XGB-H5 at η 0.1 was bound by the 2000-round cap. The selected M is then a cap, not an optimum, so XGB-H5 (exp 5) is possibly under-fitted. | unresolved issue (per-fold `rounds_at_max` flags not inspected) | `configs/xgboost_experiment5_v1.yaml:50`; `configs/spatial_features_experiment8_v1.yaml:59-60` |
| 12 | Exp 9 LSTM\|H (LSTMFusion: extra 64-unit ReLU head) is a different architecture from 6C / unified LSTM\|H (linear head). Exp 9 MLP and LSTM use a fixed candidate with no inner CV, whereas the unified benchmark uses 8-candidate nested CV. Cross-experiment numbers are not like-for-like. | correct but must be labelled (protocol difference, documented in config) | `models_neural.py:90-109` vs `lstm_h5_experiment.py:93-118` |
| 13 | AdamW decoupled weight decay (not L2 in the loss). Correct as described in the configs. | correct and verified | `mlp_h5_experiment.py:136-141` |
| 14 | Early stopping uses only matches inside the fit's training set. Inner-held and outer folds are never used for stopping. The best-epoch state is restored. | correct and verified | `mlp_h5_experiment.py:300-306, 409-414, 439`; `run_worker.py:311-313` |
| 15 | XGB rounds are selected on the same inner-held folds that score the candidate. This is the usual nested selection, with no outer leakage. | correct and verified | `xgboost_experiment.py:210-232` |
| 16 | Saved probabilities are float64 everywhere, and neural/XGB softmax is done in float64, so there is no float32 underflow path. | correct and verified | §7 |
| 17 | No class weighting or cost-sensitive training in any benchmark run | correct and verified | §6 |
| 18 | `LBFGSMLR` +T: binary temporal columns (period one-hots, `*_zero`) are standardised. This is legitimate. It changes the effective L2 strength per binary column relative to one-hot H columns, which are not standardised. | correct (design note) | `models.py:73-106` |

Nothing in the code shows outer-validation rows used for fitting, scaling, early stopping or selection
in any discriminative family. The leakage asserts are at `trainers.py:244-246, 265-266, 303-304`,
`run_training.py:139-141, 162-163, 239-240`, `run_worker.py:97-98, 312-313, 436-437` (exp 9) and
`temporal_experiment10/run_worker.py:301-302`. **verified (code)**
