# Mathematical formula reference (as implemented), 2026-12-16

This reference covers every model family evaluated on the canonical task `actions15_360current_v1`. Each
formula was checked against the code cited beside it, not against a textbook definition.

The notation follows `docs/mathematical_notation_standard.md`:
- **Events.** t is an event index, never time. e_t is the class of the current event.
- **Target.** y_t := e_{t+1}.
- **Classes.** c ∈ {1,…,K}, K = 15. Code ids are c − 1.
- **History window.** H_t^{(w)} = (e_{t−w+1},…,e_t) is oldest first. Positions before the start of the
  (match, period) sequence hold the symbol START, so the alphabet has 16 symbols.
- **Feature blocks.** **s**_t is a spatial feature vector (S-*), **t**_t a temporal feature vector (T-*), and
  x_t the full input row.
- **Physical time.** τ_t is the period-relative timestamp in seconds. The gap at lag i is
  Δτ_{t,i} = τ_{t−i+1} − τ_{t−i}.
- **Outputs.** z_{t,c} are logits. p̂_{t,c} = P̂(y_t = c | x_t).

## 1. Metrics

The evaluator is `src/unified_benchmark/evaluation.py` (`evaluate`, lines 112–130), called by the per-experiment evaluate scripts. Let N be the
number of rows.

- **Strict log loss.** 𝓛 = −(1/N) Σ_t log p̂_{t,y_t}, in nats per row. It is +∞ if any p̂_{t,y_t} = 0
  exactly. The evaluator reports `n_true_class_zero`, the count of such rows.
- **Clipped log loss** (`src/unified_benchmark/evaluation.py:74–75`):
  −(1/N) Σ_t log min(max(p̂_{t,y_t}, ε), 1 − ε), where ε is float64 machine epsilon (2.2×10⁻¹⁶) and rows are
  not renormalised. This is the scikit-learn convention. It is descriptive only, used to rank models whose
  strict value is infinite.
- **Likelihood ratio.** exp(Δ𝓛) is a geometric-mean per-row likelihood ratio. It is not an accuracy.
- **Brier score (unscaled).** (1/N) Σ_t Σ_c (p̂_{t,c} − 1[y_t = c])², with range [0, 2].
- **Classification metrics.** Accuracy, macro-F1 and weighted-F1 use the argmax decision. Shot AP is the
  one-vs-rest average precision of class Shot.
- **Calibration.** ECE_top is the top-label expected calibration error with 15 equal-width bins:
  ECE = Σ_b (n_b/N) |acc_b − conf_b|.

**Paired match bootstrap** (Exp 8–10). There are B = 1000 replicates with seed 7, drawn over the 304 matches
sorted ascending. m_{b,j} is the multiplicity of match j, Λ^A_j is the summed NLL of model A on match j, and
n_j is the number of rows of match j.
- The replicate statistic is a ratio of sums:
  Δ*_b = Σ_j m_{b,j}(Λ^A_j − Λ^B_j) / Σ_j m_{b,j} n_j.
- Confidence intervals are percentile intervals.
- The two-sided p-value is p = min(1, 2 min{(1+#{Δ*≤0})/(B+1), (1+#{Δ*≥0})/(B+1)}). Its minimum is 2/1001.
- Holm's step-down is applied over the registered confirmatory family (8 tests in Exp 10).
- The decision margin is δ = 0.002 nats.
- **Practically relevant:** Holm p < 0.05 and the 95% lower bound > δ.
- **Equivalent:** the 90% CI ⊂ (−δ, δ).

## 2. Count and probabilistic models

**FREQ** — empirical frequency (canonical baselines):

    p̂_c = (N_c + 1)/(N + K)          (Lidstone α = 1)

**MARKOV** — back-off chain of maximum order w (`src/unified_benchmark/fast_models.py:71–115`). Let C(·) be a
training count and C(u, c) the count of context u followed by class c.
- **Levels.** For each j = 2..w, the context u_j = (e_{t−j+1},…,e_t) is kept if C(u_j) ≥ n_min = 20. START
  is an ordinary context symbol.
- **Prediction.** The longest kept context is used:

      p̂(c | H_t^{(w)}) = (C(u_j, c) + α)/(C(u_j) + Kα)

- **Fallback.** If no context of length ≥ 2 is kept, the first-order table is used:

      p̂(c | e_t) = (C(e_t, c) + α)/(C(e_t) + Kα)

  If e_t is unseen in training, the smoothed frequency (N_c + α)/(N + Kα) is used.
- **Smoothing.** α is selected by nested inner CV from {0.01, 0.03, 0.1, 0.3, 1, 3, 10}.
- **MARKOV-noSTART.** The historical rule: contexts that contain START are not used. It is superseded and kept
  only for traceability.

**SMARKOV / T-MARKOV** — Markov chain with a discrete state (`src/unified_spatial_experiment9/models_count.py:220–262`).
- **State.** ζ_t is a discrete state.
  - In SMARKOV it is S-DISC-ZONE (9 levels), S-DISC-PRESS (4 levels) or S-DISC-ZP (36 levels).
  - In T-MARKOV (Exp 10) it is a stoppage indicator when w = 1. For w ≥ 2 it is a 6-level bin of Δτ_{t,1}:
    {0, (0,1], (1,3], (3,10], > 10, undefined}.
  - Historical notation: the Exp 9 documents write this state as q(s_t).
- **Levels.** For j = w..1, the key (u_j, ζ_t) is kept if C(u_j, ζ_t) ≥ 20.
- **Prediction.** The longest kept level is used:

      p̂ = (C(u_j, ζ_t, c) + α)/(C(u_j, ζ_t) + Kα)

- **Fallback.** Otherwise the history-only MARKOV above is used. When w = 0, the levels use the state alone,
  with the frequency as fallback.

**NB** — categorical naive Bayes over window positions (`src/unified_benchmark/fast_models.py:118–143`):

    log p̂(c | H) = log π_c + Σ_{j=1..w} log θ_{j}(h_j | c) − log Z
    π_c = N_c/N,   θ_j(v | c) = (C_j(v, c) + α)/(N_c + αV_j)

- V_j = 16 for older positions, which may hold START.
- V_j = 15 for the current position e_t.

**HNB** — hybrid naive Bayes (`models_count.py:127–197`). It is the NB above plus one factor per spatial column.
- **hist variant.** Each column is discretised into 10 equal-frequency bins. Counts are capped at 6, and
  categorical columns keep their own levels. Missing values form their own level. The factor is
  θ(b | c) = (C(b, c) + α)/(N_c + αL).
- **gauss variant.** For continuous columns:

      log N(s | μ_c, σ²_c) + log(1 − ρ_c)     if s is observed
      log ρ_c                                  if s is missing

  - The variance has a floor: σ²_c ≥ 10⁻³ × the pooled variance.
  - ρ_c = (M_c + α)/(N_c + 2α), where M_c is the number of rows of class c with the value missing.
  - Discrete columns are handled as in the hist variant.
- **HNB-*-T.** p̂ = softmax(z/κ), where z is the joint log score and κ > 0 is fitted by inner CV
  (`scripts/unified_spatial_experiment9/run_worker.py:123–165`).

**HMM** — 8 hidden states q_t, fitted by Baum–Welch (`models_count.py:273–310`). A is the transition matrix and
B the event emission matrix.
- **Initial state.** Filtering over the window starts from π_start if the window begins at the start of the
  sequence. Otherwise it starts from the stationary distribution π_st of A.
- **Filtering.** The forward step is α_j ∝ (α_{j−1} A) ⊙ B_{·, e_j}.
- **Prediction:**

      p̂(c | H) ∝ ((α_w A) B)_c

- **Zone emission (optional).** The last filtering step also multiplies in B^{zone}_{·, zone_t}.

## 3. Discriminative models

**MLR** — multinomial logistic regression:

    p̂(c | x) = exp(b_c + β_cᵀx) / Σ_k exp(b_k + β_kᵀx)

Two protocols differ only in the solver and in how C is chosen. Both minimise

    F(β, b) = (1/n) Σ_i [ logsumexp(z_i) − z_{i,y_i} ] + ‖β‖²_F/(2Cn)          (intercept unpenalised)

- **Exp 8/9/10 matched protocol** (`src/spatial_experiment8/models.py:222–283`, class `LBFGSMLR`):
  - C = 10, fixed.
  - The optimiser runs float32 L-BFGS-B, then float64 L-BFGS-B.
  - A fit is counted as converged iff max|∇F| ≤ 10⁻⁶. The float64 phase is capped at 3,000 iterations.
  - Spatial and temporal blocks pass through φ (see §4).
- **Unified / Exp 6A protocol.** sklearn's `newton-cholesky` solver, with C nested over {10⁻⁴,…,10⁴}.

**XGB** — gradient-boosted trees with objective `multi:softprob` and the hist method. The logits are a sum of
tree outputs, z_{t,c} = Σ_m f_{m,c}(x_t), and p̂ = softmax(z). The training objective is

    Σ_i −log p̂_{i,y_i} + Σ_m [γT_m + ½ λ Σ_leaf w²]

- **Exp 8/9/10.** θ_A: max depth 6, η = 0.2, min_child_weight 20, λ = 10, colsample 0.75. The number of rounds
  is chosen by inner match-grouped CV.
- **Exp 5/5B.** 20 random candidates. NaN values follow each split's learned default direction.

**RF** — random forest: Gini impurity, 200 trees, minimum leaf size 20, √d features per split.
- **RF-orig.** p̂ = (1/M) Σ_m leaf class frequency. This can be exactly 0, in which case 𝓛 = +∞.
- **RF-mix.** p̂ = (1−λ_mix) p̂_RF + λ_mix π, where π is the Laplace-smoothed prior and λ_mix ∈ [10⁻⁶, 0.1] is
  chosen by out-of-bag log loss.
- **Unified remedies (Exp 7 follow-up):**
  - mix_uniform and mix_prior: mixtures with the uniform distribution or with π;
  - leaf_dirichlet and leaf_laplace: smoothed leaf counts;
  - reselect_mix1e-6: the candidate is re-selected in inner CV.

## 4. Neural models (Exp 9/10)

All neural models share the following (`src/unified_spatial_experiment9/models_neural.py`).

**Preprocessing φ** (`src/spatial_experiment8/models.py:64–110`):
- Numeric columns are mean-imputed, then standardised: z = (s − mean)/sd.
- A missing indicator is added for each column with partial missingness.
- Categorical columns are one-hot encoded.
- φ is fitted on all outer-training rows, including the early-stopping matches.

**Training:**
- AdamW with η = 10⁻³, β = (0.9, 0.999), ε = 10⁻⁸ and decoupled weight decay λ_wd = 10⁻⁴ on weight tensors
  only (biases are not decayed). For a decayed parameter:

      θ_k = θ_{k−1} − η( m̂_k/(√v̂_k + ε) + λ_wd θ_{k−1} )

- Batch 512, at most 60 epochs.
- Early stopping on 10% of the outer-training matches, with patience 5. The best epoch is restored.
- The loss is cross-entropy on logits. Softmax is computed in float64 at inference.

**MLP** (`models_neural.py:57–87`). Let 𝟙(H_t) be the one-hot encoding of the window. It has
15 + 16(w − 1) columns. E is an embedding table.

    a¹_t = b¹ + Σ_{j active in 𝟙(H_t)} E_j + W_S φ(s_t, t_t)        (≡ W¹[𝟙(H_t); φ(·)] + b¹, width 128)
    a²_t = W² Dropout(ReLU(a¹_t)) + b²                                (width 64)
    z_t  = W³ Dropout(ReLU(a²_t)) + b³                                (width 15)
    p̂_t = softmax(z_t)

The dropout rate is 0.1.

**LSTM-fusion** (`models_neural.py:90–108`):

    h_t = LSTM_{2 layers × 64}( onehot₁₆(e_{t−w+1}), …, onehot₁₆(e_t) )      zero initial state, no inter-layer dropout
    u_t = [ h_t ; φ([s_t ; t_t]) ]
    z_t = W₂ Dropout₀.₁( ReLU(W₁u_t + b₁) ) + b₂,   W₁ ∈ R^{64×dim u_t}, W₂ ∈ R^{15×64}
    p̂_t = softmax(z_t)

- **FusionHead.** The same head with no sequence branch: u_t = φ(s_t).

**LSTM-6C** (Exp 6C and the unified history-only benchmark). It has the same recurrent stack but **no** fusion
hidden layer:

    z_t = W_out Dropout(h_t) + b_out

## 5. Feature blocks

| Block | Dim. | Definition (source) |
|---|---|---|
| H_w | 15 + 16(w−1) one-hot | (e_{t−w+1},…,e_t); START for positions before the sequence start |
| S-ACTOR | 9 | actor x, y; pitch third; pitch zone; distance to goal; goal-opening angle; distance to touchline, longitudinal centre line and goal line |
| S-LOCAL | 10 | nearest opponent/teammate distance; mean distance to the 3 nearest opponents/teammates; opponents/teammates within 5/10/15 m |
| S-DIRECTIONAL | 7 | teammates/opponents ahead/behind; nearest forward teammate/opponent distance; opponents in the goal corridor |
| S-SHAPE | 14 | visible-team centroids x/y, length, width, dispersion, convex-hull area; actor distance to the centroids |
| S-GEO | 40 | S-ACTOR ∪ S-LOCAL ∪ S-DIRECTIONAL ∪ S-SHAPE |
| S-VIS | 10 | visible-area fraction; visible teammate/opponent/unresolved counts; actor inside the visible area; local visible fraction 5/10/15 m; orientation-unresolved and invalid-area flags |
| S-DISC-ZONE / PRESS / ZP | 9 / 4 / 36 levels | pitch zone; opponents within 5 m ∈ {0, 1, ≥ 2, missing}; their product |
| T-CLOCK | 6 | period one-hot (3); τ_t; 1[τ_t > ν_p]; max(0, τ_t − ν_p), where ν_p is the nominal period length |
| T-GAP (per lag i) | 2 | ℓ_{t,i} = log(1 + Δτ_{t,i}/1 s), which is missing at START; o_{t,i} = 1[Δτ_{t,i} = 0] |
| T_w (aligned) | 6 + 2(w−1) | T-CLOCK plus gaps for lags 1..w−1. Dimensions: T_1 = 6, T_2 = 8, T_5 = 14 |
| T^(5) (design C) | 14 | T-CLOCK plus 4 gap lags, for any w |

Sources:
- `results/spatial_features_experiment8_2026-12-08/spatial_feature_registry.csv`;
- `src/temporal_experiment10/features.py`;
- `results/temporal_features_experiment10_2026-12-15/feature_cards/temporal_feature_cards.csv`.
