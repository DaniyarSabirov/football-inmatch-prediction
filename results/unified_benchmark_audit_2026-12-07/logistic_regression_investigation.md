# Logistic regression investigation

Questions: (1) Is the repository's logistic regression binary or multinomial? (2) What objective
does it minimise, and how is C scaled? (3) Is "logistic_F0 = markov1" true, and in what sense?
(4) How do the historical and unified fits relate?

Evidence: the installed scikit-learn 1.9 source, the fitted estimators, and the script
`scripts/unified_benchmark/investigate_logistic.py`, which writes
`tables/logistic_regression_investigation.json`. That script works on outer fold 0 only. Its
training rows are the 552,724 rows of the outer-training matches, and it performs no tuning.
Full out-of-fold comparisons are in `tables/prediction_identity_checks.csv`.

## 1. Multinomial, not binary or one-vs-rest [verified]

- scikit-learn 1.9 `_logistic.py` documents: "For multiclass problems (whenever n_classes >= 3),
  all solvers except 'liblinear' optimize the (penalized) multinomial loss". Line 416 sets
  `is_binary = n_classes == 2`, and line 418 rejects liblinear for multiclass. The repository
  uses `lbfgs` (historical `logistic_F0`, `src/sequence_models/logistic.py`) or `newton-cholesky`
  (experiment 6A and this benchmark). It never uses liblinear, and the deprecated/removed
  `multi_class` argument is not passed.
- The fitted estimator has `coef_` of shape **(15, d)**: (15, 15) for H1, (15, 31) for H2 and
  (15, 79) for H5. `intercept_` has shape (15,) and `classes_ = [0, …, 14]`, the canonical order.
  `predict_proba` equals an explicit `softmax(X Wᵀ + b)` to 1e-12
  (`test_mlr_is_softmax_of_linear_logits_and_cells_equal_rows`).
- **One-vs-rest is a different model.** `OneVsRestClassifier(LogisticRegression)` fits 15
  independent sigmoid models. On fold 0 their raw outputs do not sum to 1: row sums range over
  [0.99936, 1.00032] with H1. They have to be renormalised. With H1 both models are saturated and
  approach the same conditional frequencies, so they almost coincide (strict LL 1.160189 OvR vs
  1.160190 multinomial; max |Δp| 2.7e-4). With H2, where both models are additive, the difference is
  large: the raw OvR sigmoid sums range over **[0.729, 1.812]**, renormalised probabilities differ by
  up to **0.226** from the multinomial ones, and the fold-0 strict log loss is worse (1.114465 vs
  1.114233; Brier 0.51165 vs 0.51053). The models are different, and the repository correctly uses
  the multinomial one.

## 2. Objective and C scaling [verified]

From `_logistic.py` (lines 474, 523-528, 580, 609, 622) and `_linear_loss.py` (lines 226-229):

```
J(W, b) = (1/N) Σ_i [ log Σ_k exp(z_ik) − z_{i,y_i} ]  +  ‖W‖²_F / (2 C N),     z_i = W φ_i + b
```

with `N = Σ sample_weight` (rows, or cell counts in the aggregated fit). The intercept is not
penalised. Multiplying by N gives the textbook form `Σ_i −log p + ‖W‖²/(2C)`, which has the same
minimiser, i.e. "λ = 1/C" in the sum convention.

**Independent check.** A numpy implementation of `J` and its gradient was evaluated at the
scikit-learn solution:

| Window | C (fold 0) | Rows N | Unique cells | Newton iterations | J (numpy) | max \|∇J\| |
|---|---:|---:|---:|---:|---:|---:|
| H1 | 10 | 552,724 | 187 | 18 | 1.1577358 | 2.1e-13 |
| H2 | 10 | 552,724 | 1,197 | 23 | 1.1115307 | 3.0e-12 |
| H5 | 10 | 552,724 | 36,507 | 17 | 1.1006802 | 4.2e-15 |

A gradient of ≤ 3e-12 means the stated objective is exactly the one being minimised.

**Penalty per row.** The penalty is divided by N, so with the same C an inner-CV fit (≈ 414k rows)
is regularised slightly more per row than the refit (≈ 553k rows). This is standard and
immaterial at C = 10: the inner-CV log loss curve is flat around its minimum
(`tables/selection/MLR_*.csv`).

## 3. "logistic_F0 = markov1": what is true

**Theory** (`mathematical_verification.md` V3). With H1, MLR has one free logit per
(current class, next class) pair, so it is saturated. Without regularisation its MLE is the
first-order transition table `C(a,k)/C(a)`, which is also the Markov-chain MLE.

**Two qualifications.**

1. *Zero counts.* In fold-0 training, 38 of the 225 transitions never occur (e.g. `Carry → Carry`,
   `Shot → Dribble`, `50/50 → Goal Keeper`). Only 3 of the 15 current classes have all 15
   successors observed. For a zero count the MLE is 0, which a softmax reaches only with a logit
   of −∞. The unpenalised fit has no finite optimum.
2. *Finite regularisation.* The canonical fits use C = 10 (MLR) and α = 0.3 (Markov), each chosen
   by inner CV, so neither is exactly the MLE.

**Convergence to the MLE as C grows** (H1, fold 0, Newton–Cholesky, max 2,000 iterations):

| C | iterations | converged | max \|p − MLE\| (positive cells) | same, current classes without zero counts | max p on zero-count cells |
|---:|---:|---|---:|---:|---:|
| 1 | 16 | yes | 5.8e-3 | 2.1e-4 | 1.9e-3 |
| 10 | 18 | yes | 8.3e-4 | 2.3e-5 | 4.4e-4 |
| 100 | 21 | yes | 1.1e-4 | 2.6e-6 | 7.4e-5 |
| 1e3 | 19 | yes | 1.4e-5 | 2.8e-7 | 1.1e-5 |
| 1e4 | 18 | yes | 1.7e-6 | 3.1e-8 | 1.4e-6 |
| 1e5 | 1,999 | **no** | 4.8e-4 | 1.9e-5 | 5.4e-5 |
| 1e6 | 1,999 | **no** | 2.1e-2 | 2.5e-3 | 2.2e-3 |
| 1e8 | 1,999 | **no** | 0.95 | 0.40 | 3e-107 |

Converged fits approach the MLE at a rate of about 1/C, as the theory predicts. For C ≥ 1e5 the
solver does not converge: the zero-count logits diverge and the Hessian becomes ill-conditioned.
The C = 1e8 numbers come from a failed optimisation, not a counter-example. An earlier version of
the script, which tried only C = 1e8, reported a deviation of 0.95. That number was diagnosed and
replaced by this sweep (`code_changes.md`).

**Out-of-fold comparison** (all 690,147 rows, `tables/prediction_identity_checks.csv`):

| Pair | max \|Δp\| | mean \|Δp\| | ΔLL (A − B) | argmax agreement | max per-row \|ΔNLL\| |
|---|---:|---:|---:|---:|---:|
| historical logistic_F0 vs markov1 | 2.6e-3 | 1.0e-5 | +2.4e-6 | 100 % | 1.82 |
| unified MLR H1 vs Markov H1 | 2.6e-3 | 1.0e-5 | +2.5e-6 | 100 % | 1.82 |
| unified MLR H1 vs historical logistic_F0 (newton-cholesky vs lbfgs) | 4e-6 | 2.5e-8 | +2.1e-9 | 100 % | 2.6e-3 |
| unified Markov H1 vs historical markov1 | 0 (bit-identical) | 0 | 0 | 100 % | 0 |
| XGBoost H1 vs Markov H1 | 2.4e-3 | 2.1e-5 | −8.4e-7 | 100 % | 1.07 |

So the statement "logistic_F0 and markov1 have the same log loss (1.15850)" is **true to five
decimals**. They give identical argmax decisions on every row, and therefore identical accuracy,
F1 and confusion matrices. They are **not** the same predictions. Individual probabilities differ
by up to 0.0026. On rare rows, where a transition was (almost) never seen in training, the
per-row log loss differs by up to 1.82 nats, because pseudo-count smoothing and L2 shrinkage treat
zero counts differently. The averages agree because such rows are rare.

The thesis wording should therefore be: *"With only the current event type as input,
multinomial logistic regression is a reparametrisation of the first-order Markov chain. Both
estimate the transition matrix and differ only through their regularisation (L2 on logits vs
additive smoothing). Out of fold they agree to 2.5 × 10⁻⁶ nats in mean log loss and in every
argmax decision."* An unqualified "identical" should not be used.

## 4. Why MLR falls behind with more history

MLR is additive over window positions. Out of fold (`model_comparison.csv`):

- H1: MLR 1.158504 ≈ Markov 1.158502
- H2: MLR **1.112662** vs Markov 1.067839 and XGBoost 1.067605 (**+0.045**)
- H5: experiment 6A reported MLR-H5 1.10297, worse than Markov H2. The unified MLR-H5 is in
  `model_comparison.csv`.

The interaction between consecutive event types, i.e. which pairs occur together, carries most of
the information gained by H2. A linear-in-one-hot model cannot express that interaction. This is
a property of the model class, not an optimisation failure: every fit converged, and the gradient
norms above are ~1e-12. Adding pairwise interaction features would make MLR on H2 saturated again
and equal to the second-order chain.

## 5. Historical vs unified fits

| | historical `logistic_F0` | historical 6A `MLR-H5` | unified `MLR|H1/H2/H5` |
|---|---|---|---|
| solver | lbfgs | newton-cholesky | newton-cholesky |
| C grid | {1e-4,…,1e3} | {0.01,…,100} | {1e-4,…,1e4} (union) |
| fit on | rows | count-weighted unique cells | count-weighted unique cells |
| selected C | 10 in every fold | 10, 1, 1, 1, 10 | H1, H2: 10 in every fold; H5: 10, 1, 1, 1, 10 (= 6A) |

The unified H1 refit reproduces the historical lbfgs predictions to 4e-6 in probability. Both
solvers reach the same convex optimum up to their tolerances.
