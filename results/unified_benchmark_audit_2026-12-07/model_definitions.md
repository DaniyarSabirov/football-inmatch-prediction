# Model definitions

Common notation: `K = 15` classes in the canonical order (`canonical_task.CLASSES`); target
`y ∈ {0,…,14}`; window `x = (x_1,…,x_w) = (e_{t-w+1},…,e_t)` (see `feature_definitions.md`);
`φ(x) ∈ {0,1}^{15+16(w−1)}` the one-hot encoding (`event_history.encode`); `N` training rows.
Every model outputs a probability vector `p(·|x) ∈ Δ^{K−1}` whose column `k` is class `k`
(verified for every prediction file: rows sum to 1 within 1e-9, no negative entries, column order
fixed — `evaluation.check_probabilities`).

The *family* is the hypothesis class; the *feature configuration* is H1/H2/H5. A model
identifier is `FAMILY|H<w>` (e.g. `XGB|H2`).

---

## 1. Empirical Frequency — `FREQ|-`

`p_k = (N_k + α) / (N + Kα)`, `α = 1` (fixed, the canonical baseline). Ignores the input.
Code: `src/unified_benchmark/fast_models.py:58-68`. Equivalent to the MLE of a categorical
distribution with a symmetric Dirichlet(α) prior (posterior mean).

## 2. Markov Chain — `MARKOV|H1`, `MARKOV|H2`, `MARKOV|H5`

Order `w−1` chain with *longest-sufficient-context back-off* (`fast_models.py:71-115`):

- For context length `j = w, w−1, …, 2` the context is the suffix `c_j = (x_{w−j+1},…,x_w)`.
  The longest `j` whose context occurred at least `m = 20` times in training is used:
  `p(k | c_j) = (C(c_j, k) + α) / (C(c_j) + Kα)`.
- Otherwise the first-order table `p(k | e_t) = (C(e_t,k)+α)/(C(e_t)+Kα)`; a current class never
  seen in training falls back to the smoothed frequency table.
- `<START>` is an ordinary context symbol (primary). The historical `markov2` rule (a context
  containing `<START>` is unavailable → back off to order 1) is reproduced exactly as
  `MARKOV|H2 historical rule` and verified equal to the stored `markov2` predictions
  (`tests/test_unified_benchmark_models.py`).
- `α` is chosen by nested inner CV from `{0.01, 0.03, 0.1, 0.3, 1, 3, 10}`; `m = 20` is fixed
  (same value as the historical `markov2` minimum context count; not tuned).

This is not Katz back-off nor interpolated Kneser–Ney (no discounting mass is redistributed);
it is the simplest deterministic back-off. Higher-order chains are therefore *data-limited*:
with H5, rare contexts fall back to shorter ones (the share of rows served by each order is
reported in `tables/selection/MARKOV_H5.csv`, column `share_rows_by_level`).

`MARKOV|H1` with α → 0 is the MLE of the first-order transition matrix.

## 3. Categorical Naive Bayes — `NB|H1`, `NB|H2`, `NB|H5`

Generative model with positions conditionally independent given the target:

```
P(y=k | x) ∝ π_k ∏_{j=1}^{w} θ_{j, x_j, k},   π_k = N_k / N,
θ_{j,v,k} = (N_{j,v,k} + α) / (N_k + α V_j),   V_j = 15 (current) or 16 (lags)
```

Code `fast_models.py:118-145` (log space, log-sum-exp). Verified equal to
`sklearn.naive_bayes.CategoricalNB(alpha=α, fit_prior=True, min_categories=V)` in tests.
With H1, NB is a Lidstone-smoothed first-order Markov chain *in Bayes form*
(`θ_{1,a,k} π_k / Σ_l θ_{1,a,l} π_l`), which equals `C(a,k)/C(a)` when α → 0. It is a separate
family: with w > 1 the independence assumption is false here (consecutive events are strongly
dependent), so NB double-counts evidence and is expected to be over-confident. `α` nested.
"Gaussian NB" is not applicable (inputs are categorical); "multinomial NB" over one-hot counts is
equivalent to categorical NB up to smoothing conventions and is not run separately.

## 4. Multinomial Logistic Regression — `MLR|H1`, `MLR|H2`, `MLR|H5`

`z_k = w_k^T φ(x) + b_k`, `p = softmax(z)`; `W ∈ R^{15×d}`, `b ∈ R^{15}`.
Fitted by `sklearn.linear_model.LogisticRegression(solver="newton-cholesky", C, l1_ratio=0)`
(scikit-learn 1.9.0), which for ≥ 3 classes minimises the **multinomial** objective

```
J(W,b) = (1/N) Σ_i −log p(y_i | x_i)  +  ||W||_F² / (2 C N)
```

(intercepts not penalised; derivation from the scikit-learn source in
`logistic_regression_investigation.md`). The fit is on count-weighted unique
(window, target) cells (`aggregate_cells`), which is exactly the row objective because the loss
is a sum over rows and scikit-learn normalises by `Σ sample_weight = N`
(`fast_models.py:148-173`; equality with a row-level fit checked in tests).
`C` nested from `{1e-4, 1e-3, …, 1e4}`; `max_iter = 500`, `tol = 1e-10`.

The model is **additive across window positions**. With H1 it is saturated (any first-order
transition matrix with positive entries is representable).

## 5. XGBoost — `XGB|H1` (`XGB-F0`), `XGB|H2`, `XGB|H5` (historical, experiments 5 / 5B)

Gradient-boosted regression trees, one tree per class per round, `objective = multi:softprob`:
`z_k(x) = base_k + η Σ_{m} f_{m,k}(φ(x))`, `p = softmax(z)`. Each round minimises a second-order
expansion of the mean cross-entropy plus `γ T + ½ λ Σ leaf²` (`reg_lambda` tuned, `gamma = 0`,
`reg_alpha = 0`). `tree_method = hist`, XGBoost 3.1.3. 20 random candidates from
`max_depth {2,3,4,6,8} × learning_rate {.05,.1,.2} × min_child_weight {1,5,20,100} ×
reg_lambda {.1,1,10,100} × colsample_bytree {.5,.75,1}`; number of rounds by inner early stopping
(patience 50, max 2000). Predictions re-used from experiments 5/5B after bit-identical
re-prediction from the stored boosters.

## 6. Multilayer Perceptron — `MLP|H1`, `MLP|H2`, `MLP|H5` (H5 = experiment 6B)

`h_1 = ReLU(W_1 φ(x) + b_1)`, further `h_l = ReLU(W_l drop(h_{l−1}) + b_l)`,
`z = W_out drop(h_L) + b_out`, `p = softmax(z)`. The first layer is implemented as an
embedding-bag over the active one-hot columns (`trainers.MLPw`, `trainers.py:83-101`), which is
the same function as `nn.Linear` on the one-hot vector and the same initialisation
`U(−1/√d, 1/√d)` (verified: generic `MLPw(79)` reproduces 6B bit-identically). 8 candidates
(hidden sizes [32], [64], [64,32], [128,64]; dropout 0/0.1; weight decay 0/1e-4; lr 1e-3/3e-4).

## 7. LSTM — `LSTM|H1`, `LSTM|H2`, `LSTM|H5` (H5 = experiment 6C)

Unidirectional stateless `torch.nn.LSTM` over the `w` window positions (oldest first), each a
16-dim one-hot vector; `h_0 = c_0 = 0`; standard gates
`i,f,o = σ(W·[x_s; h_{s−1}] + b)`, `g = tanh(…)`, `c_s = f⊙c_{s−1} + i⊙g`, `h_s = o⊙tanh(c_s)`;
logits `z = W_out drop(h_w) + b_out` (`lstm_h5_experiment.LSTMH5`, lines 93-118, used
unchanged — the class accepts any window length). 8 candidates (hidden 32/64/128, 1–2 layers,
dropout 0/0.1, weight decay 0/1e-4, lr 1e-3/3e-4).
With H1 the "sequence" has length 1: the LSTM is a one-step gated network
`h = o ⊙ tanh(i ⊙ g)` with no recurrence; it can still represent any first-order table.

## 8. Random Forest — `RF|H1`, `RF|H2`, `RF|H5` (H5 = experiment 7)

`sklearn.ensemble.RandomForestClassifier` (1.9.0), Gini criterion, bootstrap, no class weights.
`p(k|x) = (1/T) Σ_t n_{t,leaf(x),k} / n_{t,leaf(x)}` — the average over `T = 200` trees of the
(bootstrap-weighted) class frequencies in the leaf reached by `x`. 8 candidates
(`max_depth` 8/16/None, `min_samples_leaf` 5/20/50, `max_features` sqrt/0.5/1.0).
**A class gets probability exactly 0 when no tree's leaf for `x` contains a training row of that
class.** This is the source of the infinite strict log loss of `RF|H5`
(`random_forest_zero_probability_audit.md`). Unsmoothed predictions are the primary RF result;
remedies are reported as separate, inner-CV-tuned variants.
Diagnostic variant `reselect_mix1e-6`: λ = 10⁻⁶ uniform mixture fixed a priori and applied to all 8
candidates *before* inner selection. It shows that strict selection excludes every deep forest,
and that the re-selected RF reaches MLP-level log loss (`random_forest_zero_probability_audit.md`
§6–7).

---

## Shared training protocol (all families)

| Item | Value |
|---|---|
| Rows | 690,147 canonical rows (same for every model) |
| Outer folds | experiment 2's 5 match-grouped folds; every row predicted once, out-of-fold |
| Hyperparameter selection | leave-one-inner-fold-out over the 4 remaining folds; criterion = pooled strict inner log loss; ties → earlier candidate |
| Outer validation fold | never used for selection, early stopping, calibration or smoothing |
| Class weights / resampling | none (all families) |
| Final model per outer fold | refit on all 4 outer-training folds with the selected setting |

Family-specific deviations inherited from the historical protocols (documented, not changed):
XGB refits on 100 % of the outer-training rows with the number of rounds from the inner CV; MLP
and LSTM hold out 10 % of the outer-training *matches* as an early-stopping subset (so they train
on 90 %), and report 3 refit seeds (primary = replicate 0); RF refits on 100 % with 3 seeds
(primary = replicate 0); count models and MLR are deterministic.
