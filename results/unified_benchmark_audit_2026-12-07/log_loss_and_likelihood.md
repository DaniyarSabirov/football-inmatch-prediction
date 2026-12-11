# Log loss, cross-entropy, negative log-likelihood and test log-likelihood

## 1. One quantity, four names

For a model `p(·|x)` and evaluation rows `(x_i, y_i)`, `i = 1…N`, natural logarithm:

| Name | Formula | Relation |
|---|---|---|
| Total (conditional) test log-likelihood | `ℓ = Σ_i ln p(y_i | x_i)` | `ℓ ≤ 0` |
| Negative log-likelihood (total) | `−ℓ` | |
| **Mean NLL = log loss = cross-entropy** | `L = −ℓ / N = −(1/N) Σ_i ln p(y_i | x_i)` | reported in all tables |
| Cross-entropy `H(q̂, p)` | `−(1/N) Σ_i Σ_k q̂_ik ln p_ik`, with one-hot `q̂_ik = 1[y_i=k]` | equals `L` |
| Perplexity | `exp(L)` | "effective number of equally likely classes" |

So "log loss", "cross-entropy" and "mean NLL" are the **same number** for hard labels; the
total log-likelihood is `−N·L`. Example (`MARKOV|H2` style, N = 690,147): a mean log loss of
1.07 corresponds to `ℓ = −738,457` nats and perplexity `e^{1.07} ≈ 2.92`.

**Units.** All numbers are in nats (log base e). To convert to bits divide by ln 2 = 0.693147.
**Reference values (K = 15):** uniform `ln 15 = 2.708050`; the class-prior (FREQ) model gives the
entropy of the target distribution, 1.596177 nats here (out-of-fold, α = 1; `model_comparison.csv`).

The log loss is a **strictly proper scoring rule** (Good 1952; Gneiting & Raftery 2007): its
expectation is uniquely minimised by the true conditional distribution. Comparing two models on
the *same* rows by `ΔL` is equivalent to the mean log-likelihood ratio
`(1/N) Σ ln p_A(y_i|x_i)/p_B(y_i|x_i)`.

## 2. Strict vs clipped log loss

- **Strict** (primary): no modification. If any `p(y_i|x_i) = 0`, `ℓ = −∞` and `L = +∞`. This is
  the mathematically correct value: the model declared an observed outcome impossible. The
  evaluator reports `n_true_class_zero` (number of such rows) next to the strict value.
- **Clipped** (descriptive sensitivity only, never used for selection):
  `L_ε = −(1/N) Σ_i ln min(max(p(y_i|x_i), ε), 1−ε)`, `ε = 2.220446e-16` (float64 machine
  epsilon) — exactly `sklearn.metrics.log_loss` in scikit-learn 1.9 (tested). It is *not* a
  proper probability evaluation, because the clipped values are not renormalised and because a
  row with `p = 0` contributes `−ln ε = 36.04` regardless of ε's justification. The clipped value
  depends on an arbitrary constant: `tables/clipping_sensitivity.csv` reports it for
  `ε ∈ {1e-15, 1e-12, 1e-9, 1e-6, 1e-4}`.
- **Clip-and-renormalise** (a *model* modification, `evaluation.clip_renormalize`):
  `q_ik = max(p_ik, ε)/Σ_j max(p_ij, ε)` is a proper distribution; it is reported as an RF remedy
  only with ε chosen *a priori* or by inner CV, never on the outer fold.

Rule applied in every table: a model with `n_true_class_zero > 0` has strict log loss **+∞**, its
clipped value is shown in a separate, labelled column, and it is ranked last on the strict
criterion. The clipped value is never presented as "the" log loss.

## 3. Why strict +∞ is not a numerical accident

`ln p` is finite for every `p > 0` representable in float64 (smallest normal 2.2e-308,
`−ln = 708.4`). An infinite value requires an *exact* zero. Softmax models (MLR, XGB, MLP, LSTM)
produce exact zeros only when a logit gap exceeds the underflow limit of the floating-point type
in which the softmax is evaluated (≈ 745 in float64, ≈ 103 in float32) — not observed here (`min_positive_probability` per model in
`tables/all_configurations_metrics.csv`). Count models with α > 0 never produce zeros. RF
produces exact zeros by construction (leaf frequencies), see
`random_forest_zero_probability_audit.md`.

## 4. Mean vs total, and comparability across row sets

Mean NLLs are comparable only on identical rows. Across tasks or row sets (e.g. scenarioD15 with
701,144 rows vs actions15 with 690,147) neither the mean nor the total is comparable: the targets
themselves differ for 15,491 common rows (`dataset_reconciliation.md`). Within this benchmark all
configurations use the identical 690,147 rows, so `ΔL` and `Δℓ = −N·ΔL` are both valid.

## 5. Implementation

| Quantity | Code |
|---|---|
| per-row strict NLL | `evaluation.nll_rows` (lines 69-71) |
| per-row clipped NLL | `evaluation.clipped_nll_rows` (74-75) |
| mean / total | `evaluation.evaluate` (123-125) |
| bootstrap with +∞ | `evaluation.replicate_metrics` (161-173), `percentile_interval` (176-189) |
| selection criterion (inner CV) | pooled strict inner NLL: `fast_models.nested_cv` (209-220); RF: experiment 7 rule, +∞ allowed |
