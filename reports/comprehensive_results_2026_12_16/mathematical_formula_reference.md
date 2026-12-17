# Mathematical formula reference (as implemented), v1.1, 2026-12-17

This reference covers every model family evaluated on the canonical task `actions15_360current_v1`. Each
formula was checked against the code cited beside it, not against a textbook definition.

**About this version.**
- v1.1 brings the notation into full agreement with `docs/mathematical_notation_standard.md`.
- It also adds explicit definitions of the decision metrics and of the three ECE conventions.
- It states the HMM initialisation exactly as implemented.
- v1.0 is preserved in `v1.0_original/mathematical_formula_reference.md`.
- See `final_audit_response_2026-12-17.md`.

## 0. Notation used here (from the standard)

| Symbol | Meaning |
|---|---|
| t | position of the current canonical observation in its (match, period) sequence; an event index, never time |
| e_t | class of the current event; y_t := e_{t+1} is the target |
| c ∈ {1,…,K}, K = 15 | class index (code id = c − 1) |
| w | window length, counting the current event |
| H_t^{(w)} = (e_{t−w+1},…,e_t) | the window, oldest first; ∅ (`<START>`, code id 15) before the sequence start |
| φ(H_t^{(w)}) | one-hot encoding of the window, width 15 + 16(w−1) |
| **s**_t, **t**_t | raw spatial (S-*) and temporal (T-*) blocks |
| s̃_t, t̃_t | the same blocks after training-fold preprocessing |
| x_t = [φ(H); s̃_t; t̃_t] | the complete encoded input |
| τ_t | period-relative timestamp in seconds |
| Δτ_{t,i} = τ_{t−i+1} − τ_{t−i} | the gap at lag i; i = 1 is the latest |
| ν_p | nominal period length |
| τ_0 = 1 s | reference time unit inside the gap logarithm |
| N | number of evaluation rows (690,147 for the canonical population) |
| N_c | number of evaluation rows with y_t = c |
| n_tr | number of training rows of a fold |
| n(a), n(a, c) | training counts of context a, and of context a followed by class c |
| n(c) | training count of class c |
| z_{t,c}, p_{t,c} | logit and predicted probability P̂(y_t = c \| x_t) |
| ŷ_t | argmax_c p_{t,c}; ties go to the smallest class id (the `numpy.argmax` rule) |
| β_c, b_c | MLR coefficient vector and intercept; C is sklearn's inverse penalty |
| α | Lidstone pseudo-count |
| n_min | minimum context count of the back-off chain, 20 |
| κ | temperature |
| λ | XGB L2 penalty |
| ω | RF mixture weight |
| q_t | HMM hidden state |
| ρ | HMM initial distribution |
| ρ^∞ | stationary distribution of A |
| f_j(·) | HMM forward (filtering) vector |
| n_tree, n_round | number of RF trees; number of boosting rounds |
| v | outer fold index |
| n_boot | number of bootstrap resamples (B is reserved for the Brier score) |

## 1. Metrics

The evaluator is `src/unified_benchmark/evaluation.py` (`evaluate`, lines 112–130). Experiments 8–10 call it
(`scripts/spatial_experiment8/evaluate.py:149`, `scripts/unified_spatial_experiment9/evaluate.py:146`,
`scripts/temporal_experiment10/evaluate_10c.py:101`). The earlier experiments (canonical baselines, Exp 4–7)
use `src/sequence_models/evaluation_v2.py`, which follows the same decision-metric conventions
(`metrics_from_confusion`, lines 43–50).

### 1.1 Probability metrics
- **Strict log loss.** 𝓛 = −(1/N) Σ_t log p_{t,y_t}, in nats per row.
  - It is +∞ if any p_{t,y_t} = 0 exactly.
  - The evaluator reports n_0 = `n_true_class_zero`, the number of such rows.
- **Clipped log loss** (`evaluation.py:74–75`). 𝓛_ε = −(1/N) Σ_t log min(max(p_{t,y_t}, ε), 1 − ε).
  - ε is float64 machine epsilon, 2.22×10⁻¹⁶.
  - Rows are not renormalised.
  - It is descriptive only: it ranks models whose strict value is infinite.
- **Likelihood ratio.** exp(Δ𝓛) is a geometric-mean per-row likelihood ratio. It is not an accuracy.
- **Brier score (unscaled).** B = (1/N) Σ_t Σ_c (p_{t,c} − 1[y_t = c])², with range [0, 2].

### 1.2 Decision metrics
These are all based on ŷ_t. Write TP_c = #{t : ŷ_t = c, y_t = c}, P̂_c = #{t : ŷ_t = c} (predicted count) and
N_c = #{t : y_t = c} (support).
- **Accuracy:** (1/N) Σ_t 1[ŷ_t = y_t].
- **Precision:** Prec_c = TP_c / P̂_c. **Zero-division convention:** Prec_c := 0 when P̂_c = 0, i.e. the class
  is never predicted (scikit-learn `zero_division=0`).
- **Recall:** Rec_c = TP_c / N_c. Every class has N_c > 0 in the canonical population; the code also sets
  0 for 0/0.
- **Per-class F1:** F1_c = 2 Prec_c Rec_c / (Prec_c + Rec_c), with F1_c := 0 when Prec_c + Rec_c = 0.
- **Macro-F1:** (1/K) Σ_{c=1}^{K} F1_c. It averages over the **fixed 15-class universe**, so a class that is
  never predicted contributes 0.
- **Weighted-F1:** Σ_c (N_c / N) F1_c.

### 1.3 Ranking metric
- **Average precision of class c** (one-vs-rest, score p_{t,c}):
  - AP_c = Σ_n (R_n − R_{n−1}) P_n over the distinct score thresholds in decreasing order.
  - Tied scores form one threshold.
  - P_n and R_n are the precision and recall at threshold n, and R_0 = 0.
  - This is `sklearn.metrics.average_precision_score`. It is not the trapezoidal area under the PR curve.
- **Shot AP** = AP_c for c = Shot (prevalence N_Shot/N = 0.0104).

### 1.4 Calibration
Top-label ECE over equal-width bins I_1,…,I_M of the confidence conf_t = max_c p_{t,c}:

    ECE_top = Σ_m (1/N) | Σ_{t: conf_t ∈ I_m} (1[ŷ_t = y_t] − conf_t) |

**Three binning conventions exist in the stored results.** Values from different conventions must not be
compared. Each master-table row names its convention (column `ece_convention`).

| Convention | Bins | Bin edges | Evaluator | Sources |
|---|---|---|---|---|
| E10 | M = 10 | [a, b) (`np.digitize`, right=False) | `src/sequence_models/evaluation_v2.py:87–110` | canonical baselines, Exp 4, 5, 5B, 6A, 6B, 6C, 7 |
| E15-floor | M = 15 | [a, b) via ⌊15·conf⌋ | `scripts/unified_benchmark/calibration_summary.py:26–33` | unified history-only benchmark |
| E15-right | M = 15 | (a, b] (`np.digitize`, right=True) | `scripts/spatial_experiment8/evaluate.py:56–83` | Exp 8, 9, 10 |

Recomputation from stored predictions (`scripts/verify_ece_conventions.py`) reproduces every stored value
exactly. For example, MLR|H5 gives 0.020095 under E10, and 0.030872 under E15-floor and E15-right.

### 1.5 Paired match bootstrap (Exp 8–10)
- There are n_boot = 1000 resamples (seed 7) of the 304 matches, sorted ascending.
- m_{b,j} is the multiplicity of match j in resample b, Λ^{(1)}_j and Λ^{(2)}_j are the summed NLL of the two compared models on match j, and n_j
  is the number of rows of match j.
- The resample statistic is a ratio of sums: Δ*_b = Σ_j m_{b,j}(Λ^{(1)}_j − Λ^{(2)}_j) / Σ_j m_{b,j} n_j. (A and B are
  avoided as model labels because they denote the HMM transition matrix and the Brier score.)
- Confidence intervals are percentile intervals.
- The p-value is p = min(1, 2 min{(1 + #{Δ*_b ≤ 0})/(n_boot + 1), (1 + #{Δ*_b ≥ 0})/(n_boot + 1)}). Its minimum
  is 2/1001.
- Holm's step-down is applied over the registered confirmatory family (8 tests in Exp 10). The margin is
  δ = 0.002 nats.
- **Practically relevant:** p_Holm < 0.05 and the 95% lower bound > δ.
- **Equivalent:** the 90% CI ⊂ (−δ, δ).

## 2. Count and probabilistic models
All counts are taken over the n_tr training rows of the fold.

**FREQ** — empirical frequency:

    p_c = (n(c) + 1)/(n_tr + K)          (Lidstone α = 1)

**MARKOV** — back-off chain of maximum order w (`src/unified_benchmark/fast_models.py:71–115`).
- **Contexts.** The context of length j is a_j = (e_{t−j+1},…,e_t). ∅ is an ordinary context symbol.
- **Levels.** For j = w, w−1, …, 2 (longest first), the first context with n(a_j) ≥ n_min = 20 is used:

      p(c | H_t^{(w)}) = (n(a_j, c) + α)/(n(a_j) + Kα)

- **Fallback.** If no such context exists, the first-order table is used:
  (n(e_t, c) + α)/(n(e_t) + Kα). If e_t is unseen in training, (n(c) + α)/(n_tr + Kα) is used.
- **Smoothing.** α comes from nested inner CV over {0.01, 0.03, 0.1, 0.3, 1, 3, 10}.
- **MARKOV-noSTART** (superseded rule) never uses contexts that contain ∅.

**SMARKOV / T-MARKOV** — chain with a discrete state ζ_t (`src/unified_spatial_experiment9/models_count.py:220–262`).
- **Prediction.** For j = w, …, 1, the first key with n(a_j, ζ_t) ≥ 20 is used:

      p = (n(a_j, ζ_t, c) + α)/(n(a_j, ζ_t) + Kα)

- **Fallback.** Otherwise the history-only MARKOV is used.
- **SMARKOV state.** ζ_t ∈ S-DISC-ZONE (9 levels), S-DISC-PRESS (4) or S-DISC-ZP (36). Historical Exp 9
  notation: q(**s**_t).
- **T-MARKOV state.** ζ_t = 1[τ_t > ν_p] when w = 1. For w ≥ 2 it is a bin of Δτ_{t,1} in
  {0, (0,1], (1,3], (3,10], > 10, undefined}.

**NB** — categorical naive Bayes over window positions (`fast_models.py:118–143`):

    log p(c | H) = log π_c + Σ_{j=1..w} log θ_j(h_j | c) − log Z
    π_c = n(c)/n_tr,   θ_j(v | c) = (n_j(v, c) + α)/(n(c) + αV_j)

- V_j = 16 for the older positions, which may hold ∅. V_j = 15 for e_t.
- π_c is unsmoothed: every class occurs in every training fold.

**HNB** — hybrid naive Bayes (`models_count.py:127–197`). It is NB plus one class-conditional factor per spatial
column.
- **hist variant.** Each column is cut into 10 equal-frequency bins. Counts are capped at 6, and missing values
  form their own level. The factor is θ(b | c) = (n(b, c) + α)/(n(c) + αL).
- **gauss variant.** For continuous columns:

      log 𝒩(s | μ_c, σ²_c) + log(1 − r_c)     if s is observed
      log r_c                                  if s is missing

  - The variance has a floor: σ²_c ≥ 10⁻³ × the pooled variance.
  - r_c = (n_miss(c) + α)/(n(c) + 2α).
  - (v1.0 wrote this probability as ρ_c, which collides with the HMM ρ.)
- **HNB-\*-T.** p = softmax(z/κ), where z is the joint log score and κ > 0 is fitted by inner CV
  (`scripts/unified_spatial_experiment9/run_worker.py:123–165`). This is post-hoc temperature scaling.

**HMM** — 8 hidden states q_t, fitted by Baum–Welch (`models_count.py:266–310`).
- **Parameters.** Transition matrix A, with A_{kl} = P(q_{t+1} = l | q_t = k). Event emission matrix Θ, with
  Θ_{k,e} = P(e | q = k). Initial distribution ρ. Stationary distribution ρ^∞, with ρ^∞A = ρ^∞
  (`stationary`, lines 266–270).
- **Window filtering, exactly as implemented** (`hmm_window_predict`, lines 273–310). Let j₀ be the first
  window position holding an observed event rather than ∅. Positions holding ∅ are skipped.
  1. **Prior of the first observed state.** π⁰ = ρ if e_{t−w+1+j₀} is the first event of its sequence;
     otherwise π⁰ = ρ^∞. This prior applies **directly** to the state of the first observed event: **no
     transition step comes before it.**
  2. **First update.** f_{j₀}(k) ∝ π⁰_k Θ_{k, e_{j₀}}.
  3. **Later positions.** f_j(l) ∝ (Σ_k f_{j−1}(k) A_{kl}) Θ_{l, e_j}, for j = j₀+1, …, w.
  4. **Optional zone emission** (factorised model). At the last position only, f_w(l) is also multiplied by
     Θ^{zone}_{l, zone_t}, unless the zone is missing.
- **Prediction:**

      p(c | H) ∝ Σ_l (f_w A)_l Θ_{l,c}

## 3. Discriminative models

**MLR** — multinomial logistic regression:

    p(c | x) = exp(b_c + β_cᵀx) / Σ_k exp(b_k + β_kᵀx)

Both protocols minimise the same objective, over the n_tr training rows:

    F(β, b) = (1/n_tr) Σ_i [ logsumexp(z_i) − z_{i,y_i} ] + ‖β‖²_F/(2C n_tr)       (b unpenalised)

This is equivalent to sklearn's summed loss + ‖β‖²/(2C), so C acts like 1/λ on the summed loss.
- **Exp 8/9/10 matched protocol** (`src/spatial_experiment8/models.py:222–283`, `LBFGSMLR`).
  - C = 10.
  - Optimiser: float32 L-BFGS-B, then float64 L-BFGS-B.
  - A fit converges iff max|∇F| ≤ 10⁻⁶. The float64 phase is capped at 3,000 iterations.
- **Unified / Exp 6A protocol.** `newton-cholesky`, with C nested over {10⁻⁴,…,10⁴}.

**XGB** — `multi:softprob` with the hist method.
- **Model.** z_{t,c} = Σ_{r=1}^{n_round} f_{r,c}(x_t), and p = softmax(z).
- **Objective:**

      Σ_i −log p_{i,y_i} + Σ_r Σ_c [ γ |L_{r,c}| + ½ λ Σ_{l ∈ L_{r,c}} ϖ_l² ]

  Here L_{r,c} is the leaf set of tree (r, c) and ϖ_l are the leaf values. (v1.0 wrote γT_m and w; T and w
  are reserved.) γ = 0 is fixed (`configs/spatial_features_experiment8_v1.yaml:58`), so the leaf-count term
  vanishes in Exp 8–10.
- **Exp 8/9/10.** Max depth 6, η = 0.2, min_child_weight 20, λ = 10, colsample 0.75. n_round is chosen by inner
  match-grouped CV.
- **Exp 5/5B.** A random search over 20 candidates.
- Missing values follow each split's learned default direction.

**RF** — Gini impurity, n_tree = 200, minimum leaf size 20, √d features per split.
- **RF-orig.** p_c = (1/n_tree) Σ_{r=1}^{n_tree} π̂_{r,c}(x), where π̂_{r,c}(x) is the class-c frequency in the
  leaf of tree r reached by x. Exact zeros are possible, giving 𝓛 = +∞.
- **RF-mix.** p = (1 − ω) p_RF + ω π^L, where π^L_c = (n(c) + 1)/(n_tr + K) is the Laplace prior. ω is chosen
  by out-of-bag log loss from [10⁻⁶, 0.1]. (v1.0 wrote λ_mix; the standard uses ω.)
- **Unified remedies.** Uniform or prior mixture; Dirichlet or Laplace leaf smoothing; re-selection with
  ω = 10⁻⁶.

## 4. Neural models (Exp 9/10)

**Preprocessing** (`src/spatial_experiment8/models.py:64–110`). The fitted map takes **s**_t ↦ s̃_t and
**t**_t ↦ t̃_t, column by column.
- Numeric columns: (value − mean)/sd, with missing values imputed by the mean (so they become 0).
- A missing indicator is added for each partially missing column.
- Categorical columns are one-hot encoded.
- It is fitted on all outer-training rows, including the early-stopping matches. It uses no labels and never
  the validation fold.

**Training** (`src/unified_spatial_experiment9/models_neural.py:118–125, 166–240`).
- AdamW with η = 10⁻³, β = (0.9, 0.999), ε = 10⁻⁸ and decoupled decay λ_wd = 10⁻⁴ on weight tensors only:

      θ_k = θ_{k−1} − η( m̂_k/(√v̂_k + ε) + λ_wd θ_{k−1} )

- Batch 512, at most 60 epochs.
- Early stopping on 10% of the outer-training matches, with patience 5. The best epoch is restored.
- The loss is cross-entropy on logits. Softmax is computed in float64 at inference.

**MLP** (lines 57–87). The first layer is stored as an embedding table: row j is the j-th column of W¹ for the
one-hot part.

    a¹_t = b¹ + Σ_{j active in φ(H_t^{(w)})} W¹_{·,j} + W_S [s̃_t; t̃_t]   (≡ W¹ x_t + b¹, width 128)
    a²_t = W² Dropout(ReLU(a¹_t)) + b²                                   (width 64)
    z_t  = W³ Dropout(ReLU(a²_t)) + b³                                   (width 15)

The dropout rate is 0.1, active only during training.

**LSTM-fusion** (lines 90–108):

    h_t = LSTM_{2×64}( onehot₁₆(e_{t−w+1}), …, onehot₁₆(e_t) )     zero initial state, no inter-layer dropout
    u_t = [ h_t ; s̃_t ; t̃_t ]
    z_t = W₂ Dropout₀.₁( ReLU(W₁u_t + b₁) ) + b₂,   W₁ ∈ ℝ^{64×dim u_t}, W₂ ∈ ℝ^{15×64}

- **FusionHead.** The same head with u_t = s̃_t only.
- **LSTM-6C.** There is no fusion hidden layer: z_t = W_out Dropout(h_t) + b_out.

## 5. Feature blocks and information cut-off

| Block | Dim. | Definition |
|---|---|---|
| φ(H_t^{(w)}) | 15 + 16(w−1) | one-hot of (e_{t−w+1},…,e_t) |
| S-ACTOR | 9 | actor x, y; pitch third; pitch zone; distance to goal; goal-opening angle; distances to touchline, longitudinal centre line, goal line |
| S-LOCAL | 10 | nearest opponent/teammate distance; mean distance to the 3 nearest opponents/teammates; opponents/teammates within 5/10/15 m |
| S-DIRECTIONAL | 7 | teammates/opponents ahead/behind; nearest forward teammate/opponent distance; opponents in the goal corridor |
| S-SHAPE | 14 | visible-team centroids x/y, length, width, dispersion, convex-hull area; actor distance to the centroids |
| S-GEO | 40 | S-ACTOR ∪ S-LOCAL ∪ S-DIRECTIONAL ∪ S-SHAPE |
| S-VIS | 10 | visible-area fraction; visible teammate/opponent/unresolved counts; actor inside the visible area; local visible fraction 5/10/15 m; orientation-unresolved and invalid-area flags |
| S-DISC-ZONE / PRESS / ZP | 9 / 4 / 36 levels | pitch zone; opponents within 5 m ∈ {0, 1, ≥ 2, missing}; their product |
| T-CLOCK | 6 | period one-hot (3); τ_t; 1[τ_t > ν_p]; max(0, τ_t − ν_p) |
| T-GAP (lag i) | 2 | ℓ_{t,i} = log(1 + Δτ_{t,i}/τ_0), missing iff e_{t−i} does not exist (∅); o_{t,i} = 1[Δτ_{t,i} = 0], 0 if missing |
| T_w (aligned) | 6 + 2(w−1) | T-CLOCK + lags 1..w−1: T_1 = 6, T_2 = 8, T_5 = 14 |
| T^(5) (design C) | 14 | T-CLOCK + 4 lags for any w |

**Temporal information cut-off** (`src/temporal_experiment10/features.py`, docstring lines 10–15). Each temporal
feature is a function of two things:
- **e_t's own timestamp τ_t**, which T-CLOCK and every gap Δτ_{t,1} = τ_t − τ_{t−1} use;
- **the timestamps of the canonical observations preceding e_t** in StatsBomb index order within the same match
  period.

So the records used have index **≤ index(e_t)**, not strictly smaller. (v1.0 of the comprehensive report wrote
"lower index than e_t", which was inaccurate.) No record with a larger index is used, and nor are τ_{t+1},
durations, possession fields or the actual period length. Windows and counts are defined by index order,
never by "timestamp ≤ τ_t".

**Spatial information cut-off.** Spatial features use only the 360 snapshot of e_t itself.

Sources:
- `results/spatial_features_experiment8_2026-12-08/spatial_feature_registry.csv`;
- `src/temporal_experiment10/features.py`;
- `results/temporal_features_experiment10_2026-12-15/feature_cards/temporal_feature_cards.csv`.
