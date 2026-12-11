# Mathematical verification

Each statement is (a) derived, (b) linked to the code that implements it and (c) checked
numerically. "Test" = `tests/test_unified_benchmark_*.py`; "table" = file under `tables/`.

## V1. Count aggregation leaves every objective unchanged

All rows with the same window `x` and target `y` contribute identical terms to any
row-additive objective, so `Σ_i ℓ(θ; x_i, y_i) = Σ_c n_c ℓ(θ; x_c, y_c)` over unique cells `c` with
counts `n_c` (`event_history.aggregate_cells`, lines 139-153). For scikit-learn's
`LogisticRegression` the data term is divided by `Σ sample_weight = Σ_c n_c = N`, and the penalty
is `‖W‖²/(2CN)` with the same `N`, so the cell fit and the row fit have the same objective and the
same minimiser. **Checked:** `test_mlr_is_softmax_of_linear_logits_and_cells_equal_rows`
(synthetic data: cell fit and row fit give probabilities equal to 1e-7 absolute; predict_proba equals an explicit softmax to 1e-12); experiment 6A's `fit_verification.csv`
did the same on real data (historical, not modified).

## V2. scikit-learn 1.9 `LogisticRegression` minimises the multinomial objective

From the installed source (`.venv/lib/python3.11/site-packages/sklearn/linear_model/`):

- `_logistic.py` docstring: "For multiclass problems (whenever n_classes >= 3), all solvers
  except 'liblinear' optimize the (penalized) multinomial loss"; `is_binary = n_classes == 2`
  (line 416); liblinear rejected for multiclass (line 418).
- `sw_sum = n_samples if sample_weight is None else sum(sample_weight)` (line 474);
  `l2_reg_strength = 1.0 / (C * sw_sum)` (lines 580, 609, 622).
- Loss: `HalfMultinomialLoss` (lines 523-528), documented in `_loss/loss.py` as "categorical
  cross-entropy … negative log-likelihood of the multinomial distribution",
  `loss_i = log Σ_k exp(z_ik) − z_{i,y_i}`.
- `_linear_loss.py` lines 226-229: `l2_penalty = 0.5 · l2_reg_strength · ‖W‖²` (intercept
  excluded); gradient `(1/s) Xᵀ(P − Y) + l2_reg_strength · W`.

Hence `J(W,b) = (1/N) Σ_i −ln softmax(Wφ_i + b)_{y_i} + ‖W‖²_F/(2CN)`.
**Checked numerically** (`scripts/unified_benchmark/investigate_logistic.py` →
`tables/logistic_regression_investigation.json`): at the scikit-learn solution an independent
numpy implementation of this `J` has gradient max-norm ≈ 0 (values in
`logistic_regression_investigation.md`), `coef_` has shape (15, d) and `classes_ = 0..14`.

## V3. First-order Markov chain = saturated MLR on H1 (in the unregularised limit)

With H1, `φ(x) = e_a` (one-hot of the current class `a`), so `z_k(a) = b_k + W_{k,a}`: one free
logit per (a, k) up to an additive constant per `a` (softmax gauge). The conditional
log-likelihood separates over `a`:

`ℓ = Σ_a Σ_k C(a,k) ln p_k(a)`, maximised under `Σ_k p_k(a) = 1` by `p_k(a) = C(a,k)/C(a)`.

So MLR(H1, C → ∞) and the Markov MLE (α → 0) coincide on every `a` with all `C(a,k) > 0`. If some
`C(a,k) = 0`, the MLE is `p_k(a) = 0`, which the softmax reaches only with `W_{k,a} → −∞`: there
is no finite optimum, and the L2 penalty (or the Markov pseudo-count α) keeps it positive. With
the finite C and α chosen by inner CV the two models differ slightly; the size of the difference
is measured in `tables/prediction_identity_checks.csv` and discussed in
`logistic_regression_investigation.md`. **Checked:** saturation to the MLE with C = 1e8 (fold 0)
in `tables/logistic_regression_investigation.json`.

Gauge: with the penalty on `W` only, the optimum satisfies `Σ_k W_{k,j} = 0` for every input
column `j` (adding a constant `c_j` to column `j` of all classes leaves the likelihood unchanged
and `Σ_k (W_{k,j} + c_j)²` is minimised at `c_j = −mean_k W_{k,j}`). Coefficients are therefore
identifiable only up to this convention; probabilities are unaffected.

## V4. Additive smoothing = posterior mean under a symmetric Dirichlet prior

For a categorical distribution with counts `C_k`, prior `Dir(α,…,α)`, the posterior is
`Dir(C_k + α)` with mean `(C_k + α)/(Σ C + Kα)` — the FREQ (α = 1) and MARKOV formulas
(`fast_models.py:58-115`). **Checked:** `test_markov_h1_equals_historical_markov1_and_h2_historical_rule_equals_markov2`: on synthetic
sequences the unified Markov H1 equals the historical `markov1_table` bit-identically and the historical-rule H2 equals
`markov2_predict` to 1e-15; on the real data the full out-of-fold comparison is in `tables/prediction_identity_checks.csv`.

## V5. Naive Bayes on H1 is a (differently) smoothed first-order chain

`p(k|a) ∝ π_k θ_{a,k} = (N_k/N)(N_{a,k} + α)/(N_k + 15α)`. For α → 0 this is
`∝ N_{a,k}`, i.e. `C(a,k)/C(a)` — the Markov MLE. For α > 0 the smoothing is per *class*
(denominator `N_k + 15α`), not per context as in the Markov chain, so the two differ.
**Checked:** `test_nb_on_h1_is_a_smoothed_markov1` (the formula above, α = 0.5) and
`test_categorical_nb_equals_sklearn` (relative tolerance 1e-10 vs `sklearn.naive_bayes.CategoricalNB`, α ∈ {0.01, 1, 10}).
With w > 1, NB multiplies one likelihood factor per position: if consecutive events are
dependent, evidence is counted more than once and the posterior is over-confident
(`naive_bayes_investigation.md`).

## V6. Random-forest probabilities can be exactly zero

`p_k(x) = (1/T) Σ_t c_{t,ℓ_t(x),k} / n_{t,ℓ_t(x)}` with bootstrap-weighted leaf counts. `p_k(x) = 0`
⇔ class `k` is absent from every leaf reached by `x`. With `min_samples_leaf = 5` and deep trees,
leaves of rare contexts are small and often pure. The strict log loss is `+∞` as soon as one
evaluation row has its true class at 0 (`random_forest_zero_probability_audit.md`). Softmax models
cannot produce exact zeros at the observed logit ranges (`min_positive_probability` per model in
`tables/all_configurations_metrics.csv`).

## V7. Metric definitions

Hand-computed and independent-reference checks of every metric (`evaluation_metrics.md` §5):
NLL `−(ln .7 + ln .1 + ln .5)/3`; Brier `0.76667`; perfect = 0 / 0; uniform = `ln 15`, `14/15`;
zero true class → strict `+∞`, clipped `−ln ε`; AP step-wise with ties; macro-F1 over 15 classes with
an absent class = `2/15` in the synthetic case; binary log loss = logistic loss; bootstrap
replicates equal direct recomputation on resampled rows, including `+∞`.

## V8. Strict log loss is proper; clipping is not a probability evaluation

For `q` the true conditional distribution, `E_q[−ln p_Y] = H(q) + KL(q‖p)`, uniquely minimised at
`p = q` (Gibbs' inequality). Clipping without renormalisation replaces `p_y` by `max(p_y, ε)`,
which is not the probability of a distribution over the 15 classes, and its value depends on ε
(`tables/clipping_sensitivity.csv`). Clip-and-renormalise is a proper distribution but is a
*different model*; it is reported only as an RF remedy.

## V9. Cluster bootstrap with infinite values

A replicate draws matches with multiplicities `m_j`; strict NLL `= Σ_j m_j S_j / Σ_j m_j n_j` with
per-match finite sums `S_j`, set to `+∞` iff `Σ_j m_j z_j > 0` (`z_j` = zero-probability rows in
match `j`) (`evaluation.replicate_metrics`, lines 161-173). Differences `∞ − ∞` are undefined and
counted (`n_replicates_undefined`), never silently dropped. **Checked:**
`test_bootstrap_matches_direct_recomputation_and_handles_infinity`,
`test_percentile_interval_with_infinite_replicates`.

## V10. No leakage by construction

- Windows end at `e_t`; target is `e_{t+1}` (manifest check); lags never cross sequences.
- Inner CV uses only the four outer-training folds; `nested_cv` raises if an outer-validation
  match appears in any inner set (`fast_models.py:212-213`); the RF remedies do the same
  (`rf_remedies.py`), and the neural/RF drivers use 6B/6C/7's split functions.
- The final-test match ids are asserted absent when the data are loaded (`data.load_inputs`).
