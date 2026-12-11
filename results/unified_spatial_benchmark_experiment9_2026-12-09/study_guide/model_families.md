# Study guide, part 2 — every model family in detail

Notation: `e_t` is the current event (15 classes; 16 symbols with `<START>` = 15), `H_w = (e_{t-w+1}, …, e_t)`,
`s_t` is the current 360 snapshot, `φ(s_t)` its preprocessed spatial vector, and `y = e_{t+1}` the target. `π_k`
is the class prior, `K = 15`. Paths are relative to the repository root; line numbers refer to the code as
shipped with experiment 9.

---------------------------------------------------------------------------------------------------------------
## 1. Empirical frequency (FREQ)
- **What it does.** It always predicts the training class frequencies: `p_k = (N_k + 1)/(N + K)`.
- **Inputs.** None. A "spatial FREQ" would no longer be unconditional, so the S-DISC conditional frequency is
  SMARKOV on `S-DISC-q` (§4).
- **Training.** Counting. **Probabilities.** Constant.
- **Assumptions, strengths, weaknesses.** None, so it cannot overfit; it is the floor that every model must beat.
- **Code.** Unified-benchmark predictions, re-used (`src/unified_spatial_experiment9/sources.py:43 load_unified`).
- **Interpretation.** `L_FREQ = 1.596` nats is the reference for "how much do the inputs explain?".

## 2. Markov chain (MARKOV) — original
- **Equation.** `p(y | H_w) = (n(H^{(j)}, y) + α) / (n(H^{(j)}) + Kα)`, where `H^{(j)}` is the longest suffix of
  `H_w` (j = w, …, 1) seen at least 20 times. Otherwise the chain backs off to a shorter suffix, and finally to the
  frequency.
- **Training.** Counts; α by nested inner CV. **Assumption.** The next event depends only on the last w events.
- **Strength.** Exact, transparent, calibrated by construction. **Weakness.** The number of contexts grows as 16^w,
  so long windows back off often.
- **Code.** `src/unified_benchmark/fast_models.py:71 MarkovBackoff`; predictions re-used.

## 3. Spatial Markov chain (SMARKOV) — adapted spatial version
- **Spatial input.** It cannot use continuous `φ(s_t)`, so it uses a discrete level `q_t = q(s_t)`:
  - ZONE: 3 × 3 grid, 9 levels;
  - PRESS: opponents within 5 m ∈ {0, 1, ≥2, missing}, 4 levels;
  - ZP: both, 36 levels.

  Cut points are fixed in advance (`models_count.py:200 discrete_state`).
- **Equation.** `p(y | H_w, q) = (n(H^{(j)}, q, y) + α)/(n(H^{(j)}, q) + Kα)` for the longest suffix with at least
  20 training rows in state `(H^{(j)}, q)`. Otherwise it uses the original MARKOV prediction (back-off).
- **Derivation check.** If `q` has one level, the counts are those of MARKOV, so SMARKOV = MARKOV
  (test `test_spatial_markov_with_constant_state_equals_markov_backoff`).
- **Code.** `src/unified_spatial_experiment9/models_count.py:220 SpatialMarkov`; worker
  `scripts/unified_spatial_experiment9/run_worker.py:170 fold_smarkov`.
- **Interpretation.** The gain over MARKOV shows how much a coarse field position and pressure level explain,
  using the most transparent model possible.

## 4. Naive Bayes (NB) and hybrid naive Bayes (HNB)
- **Equation (categorical NB).** `log p(y | H_w) = log π_y + Σ_j log P(e_{t-w+1+j} | y) − log Z`.
- **Hybrid.** Add `Σ_f log P(s_{t,f} | y)` for each spatial column `f`:
  - categorical columns (zones, capped counts, binaries): Lidstone-smoothed tables;
  - continuous columns (HNB-hist): 10 equal-frequency bins from the fit partition, so `P(bin | y)` is a
    histogram density;
  - continuous columns (HNB-gauss): a Gaussian density;
  - missing values: their own level (hist) or a Bernoulli missingness indicator (gauss).

  The prior is counted once.
- **Assumption.** All inputs are independent given `y`. This is false for S-GEO: for example, "opponents within 5 m"
  and "within 10 m" are strongly correlated. The sum therefore counts the same evidence several times, and the
  posterior becomes far too sharp (over-confident).
- **Temperature variants (HNB-…-T).** `p_T = softmax(z / T)` with `z` the joint log-likelihood. `T > 1` flattens the
  posterior; it is fitted on inner out-of-fold predictions (training rows only). Because `log p = z − log Z`,
  `softmax(log p / T) = softmax(z / T)` (audit 1, check I).
- **Code.** `models_count.py:76 SpatialDiscretiser`, `:127 HybridNB`; worker `run_worker.py:135 fold_hnb`,
  `:123 fit_temperature`. Test: HNB with no spatial columns equals scikit-learn's `CategoricalNB`.
- **Interpretation.** Compare HNB-hist with HNB-hist-T. The difference is pure calibration, because the class
  ranking is identical for every `T`.

## 5. Multinomial logistic regression (MLR)
- **Equation.** `p(y = k | x) = exp(β_k·x) / Σ_l exp(β_l·x)`, where `x = [onehot(H_w); φ(s_t)]`, with L2 penalty
  `1/(2C)·||β||²` and C = 10.
- **Training.** Convex. L-BFGS in float32, followed by an exact float64 Newton polish (gradient ≤ 1e-6).
- **Assumption.** The log-odds are additive and linear in each standardised feature, so there are no interactions
  such as "pressure matters only near goal".
- **Code.** `src/spatial_experiment8/models.py:222 LBFGSMLR`, `:192 newton_polish`, `:64 SpatialPreprocessor`
  (experiment-8 protocol, called by `run_worker.py:349 fold_exp8`).

## 6. Gradient-boosted trees (XGB)
- **Equation.** `z_k(x) = Σ_m f_{m,k}(x)` (regression trees), then `p = softmax(z)`. Rounds are chosen by nested
  inner CV.
- **Strength.** Learns interactions and thresholds automatically, and handles missing values natively.
- **Code.** `src/spatial_experiment8/models.py:299 xgb_design`, `:306 lockstep_curve`; experiment-8 run_training.

## 7. Random forest (RF-orig, RF-mix)
- **RF-orig.** The average of 200 deep trees' leaf class frequencies. A class absent from all reached leaves gets
  probability exactly 0. If that class happens, the strict log loss is `−log 0 = +∞`. One such row makes the mean
  infinite.
- **RF-mix.** `p̃ = (1 − λ) p_RF + λ π` (π = Laplace prior of the training rows). This is a mixture of two
  distributions, so it is still a distribution, and `p̃_k ≥ λ π_k > 0`. λ is chosen by the out-of-bag strict log
  loss: each training row is scored only by the trees that did not see it (exact OOB indices, test against
  scikit-learn).
- **Code.** `src/unified_spatial_experiment9/models_rf.py:45 fit_predict_forest`, `:96 select_lambda`, `:109 mix`;
  worker `run_worker.py:226 fold_rf`; sensitivity `:253 fold_rf_lambda_inner_cv`.

## 8. Multilayer perceptron (MLP)
- **Equation.** `a_1 = ReLU(W_1 [onehot(H_w); φ(s_t)] + b_1)` (128 units), then `a_2 = ReLU(W_2 a_1 + b_2)` (64 units),
  then `p = softmax(W_3 a_2 + b_3)`. Dropout is 0.1. The one-hot block is implemented as a sum of embedding rows,
  which is mathematically identical to multiplying by the one-hot vector (test `test_mlp_first_layer_equals_linear_on_concatenated_onehot_and_spatial`).
- **Training.** AdamW (lr 1e-3, weight decay 1e-4), batch 512, early stopping on held-out training matches.
- **Code.** `src/unified_spatial_experiment9/models_neural.py:57 MLPFusion`, `:166 train`;
  worker `run_worker.py:298 fold_neural`.

## 9. LSTM with late fusion (LSTM, FusionHead)
- **Equations (per step j, input x_j = onehot(e_j)).**
  - Gates: `i, f, o = σ(W x_j + U h_{j−1} + b)`.
  - Candidate cell: `g = tanh(…)`.
  - Updates: `c_j = f ⊙ c_{j−1} + i ⊙ g`, `h_j = o ⊙ tanh(c_j)`.

  Two layers with 64 units. The state starts at zero for each window. After `e_t`: `u_t = [h_t; φ(s_t)]`, then
  `ReLU(W u_t)` (64 units), then softmax.
- **Why late fusion.** The task gives the snapshot of the current event only, so there is no `s_{t−1}` to feed at
  earlier steps.
- **FusionHead.** For spatial-only cells, the same head is applied to `φ(s_t)` alone. It is not an LSTM and is named
  separately.
- **Code.** `models_neural.py:90 LSTMFusion`. Audit 1, check G, re-implements the cell in NumPy.

## 10. Hidden Markov model (HMM, exploratory)
- **Model.** Hidden phase `z_t ∈ {1..8}`, transitions `A`, event emissions `B^E`. The spatial variant also emits
  the zone (`B^Z`, factorised).
- **Prediction.**
  - Filter the window: `α_j ∝ (α_{j−1} A) ⊙ B^E[:, e_j]`, starting from the stationary distribution, or from the
    start distribution if the window begins the sequence.
  - Then `p(e_{t+1}) = α_t A B^E`.
- **Training.** Baum–Welch, 200 iterations (the cap was reached; the objective was monotone).
- **Code.** `src/sequence_models/categorical_hmm.py:83 CategoricalHMM`, `models_count.py:273 hmm_window_predict`.

---------------------------------------------------------------------------------------------------------------
## Distinctions you should be able to explain
- **Family vs variant.** The family is "random forest"; the variants are RF-orig and RF-mix (same trees, different
  probability rule).
- **Feature set vs architecture.** H5+S-GEO is what the model sees; MLP or LSTM is how it processes it. The
  benchmark crosses the two.
- **History vs spatial information.** History is the sequence of event types. Spatial information is the geometry
  of the current snapshot. The two complement each other: space is not a substitute for history.
- **Discrete vs continuous spatial.** S-DISC (fixed bins, for counting models) vs S-GEO (50 real-valued columns).
  S-DISC loses information but keeps count models exact.
- **MLP vs LSTM.** The MLP sees the window as one flat vector. The LSTM reads it in order and summarises it in
  `h_t`.
- **Original vs smoothed RF.** See §7. Smoothing removes +∞, and λ is small.
- **Categorical vs hybrid NB.** Hybrid adds spatial likelihoods. It needs temperature scaling because of correlated
  columns.
- **Original vs spatial Markov.** The state `H_w` becomes `(H_w, q)`, with back-off to the original.
- **Log loss vs accuracy.** Log loss scores the whole distribution. Accuracy scores only the arg-max. A model can
  improve log loss (better probabilities for rare events) without changing accuracy.
- **Statistical significance vs practical relevance.** With 690k rows, tiny differences (1e-4 nats) can be
  "significant". Judge relevance by Δ in nats, R in %, and the share of matches that improve.

## Worked example (one row)
Run:
```
.venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id 3764440 --position 200 \
    --variants MARKOV XGB SMARKOV --configs H2 H2+S-GEO H2+S-DISC-ZP --all-probs --plot /tmp/snap.png
```
The current event is a Pass in the attacking half, and the observed next event is a Carry. MARKOV-H2 gives
`p(Carry) = 0.585`, a log-loss contribution of `−log 0.585 = 0.537` nats. XGB-H2+S-GEO gives `p(Carry) = 0.537`
(0.621 nats), so space makes this particular row slightly worse. That is normal: Δ is an average over 690,147
rows, and individual rows can go either way.

## Demonstration CLI commands
```
.venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --list-matches 5
.venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id <id> --position <n> --window H5
.venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --row-id <row> --variants LSTM RF-mix HNB-hist-T \
    --configs H5 H5+S-LOCAL H5+S-GEO+S-VIS --all-probs
.venv/bin/python scripts/unified_spatial_experiment9/demo_predict.py --match-id <id> --plot snapshot.png
```
A final-test match id is refused before any file is read:
`REFUSED: match … belongs to the held-out final test set`. The observed next event is displayed only for
retrospective evaluation. Predictions are the stored out-of-fold probabilities of the fold that excluded the
match.
