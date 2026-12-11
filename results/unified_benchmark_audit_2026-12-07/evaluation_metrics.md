# Evaluation metrics

One evaluator for every model: `src/unified_benchmark/evaluation.py` (function `evaluate`,
lines 112-135). It receives the canonical labels `y_i ∈ {0,…,14}` (from the manifest) and an
`N × 15` probability matrix whose column `k` is canonical class `k`. Before any metric is
computed, every prediction file is aligned to the manifest (`event_id`, `match_id`, `fold_id`,
`y` identical and in the same order) and validated (`check_probabilities`, lines 48-62: shape
`(N, 15)`, finite, non-negative, rows sum to 1 within 1e-9). There is **no label encoder**
anywhere: class ids are the canonical ids, so a column permutation cannot occur silently
(regression test `test_incorrect_column_order_changes_every_probability_metric`).

## 1. Probability metrics (proper scoring rules)

| Metric | Definition | Code | Range / reference values (K = 15) |
|---|---|---|---|
| **Strict log loss** (mean NLL, nats) | `L = −(1/N) Σ_i ln p_{i,y_i}`; **+∞ if any `p_{i,y_i} = 0`** | `nll_rows` 69-71 | `[0, ∞]`; uniform = ln 15 = 2.70805 |
| Strict total log-likelihood | `ℓ = Σ_i ln p_{i,y_i} = −N·L` | `evaluate` 123 | `(−∞, 0]` |
| Clipped log loss (sensitivity only) | `−(1/N) Σ ln min(max(p_{i,y_i}, ε), 1−ε)`, `ε` = float64 eps = 2.22e-16 | `clipped_nll_rows` 74-75 | = `sklearn.metrics.log_loss` 1.9 (test) |
| Clip-and-renormalise (remedy, not a metric) | `q_ik = max(p_ik, ε) / Σ_j max(p_ij, ε)` | `clip_renormalize` 78-81 | proper distribution |
| **Brier score (unscaled)** | `(1/N) Σ_i Σ_k (p_ik − 1[y_i=k])²` | `brier_rows` 84-86 | `[0, 2]`; uniform = 14/15 = 0.93333 |
| Brier / K | the above divided by 15 | `evaluate` 126 | reported separately, never mixed |

The repository's historical tables use the **unscaled** multiclass Brier (Brier 1950's original
multi-category definition). Some libraries report a per-class mean (÷K) or a one-vs-rest binary
Brier; numbers from different conventions are not comparable.

## 2. Decision metrics (argmax)

`ŷ_i = argmax_k p_ik`, ties → smallest class id (`numpy.argmax`; tie case in `test_hand_example_three_rows`).

| Metric | Definition |
|---|---|
| Accuracy | `(1/N) Σ 1[ŷ_i = y_i]` |
| Precision_k / Recall_k / F1_k | from the 15×15 confusion matrix; `0/0 → 0` (scikit-learn `zero_division=0`); `precision_defined` flag reported |
| **Macro-F1** | mean of F1_k over the **fixed 15-class universe** (a never-predicted class contributes 0) |
| Weighted-F1 | `Σ_k (N_k/N) F1_k` |
| `n_classes_predicted` | number of classes that are the argmax for at least one row |

Because Pass (40.2 %) and Carry (33.0 %) dominate, argmax decisions of well-calibrated models
almost never choose rare classes; macro-F1 therefore rewards *mis*calibration toward rare
classes and is a secondary metric. Model selection uses only the strict log loss.

## 3. Ranking metric

Shot AP: one-vs-rest **average precision** of class Shot with score `p_{i,Shot}`:
`AP = Σ_n (R_n − R_{n−1}) P_n` over distinct thresholds in decreasing order, tied scores forming
one threshold — `sklearn.metrics.average_precision_score` (step-wise, *not* the trapezoidal PR
AUC; Davis & Goadrich 2006). Prevalence baseline = 0.01045 (a random scorer's expected AP).
Count models (H1) produce only 15 distinct scores, so many ties: AP is computed exactly with the
tie convention above (test `test_average_precision_with_ties_is_stepwise_not_trapezoid`). Macro-AP (mean over 15 classes) is also
reported.

## 4. Uncertainty

Match-level (cluster) bootstrap, 1,000 replicates, seed 7, the same match draws as all canonical
experiments (`multiplicities`, lines 154-158 = `evaluation_v2.bootstrap_multiplicities`).
Per-match sufficient statistics (`per_match`) give exact replicate metrics; a strict-log-loss
replicate is +∞ exactly when it draws a match containing a zero true-class probability
(`replicate_metrics` 164), and percentile endpoints touching +∞ replicates are +∞
(`percentile_interval`). Paired differences use the **same** draws for both models.

## 5. Verification levels

1. **Hand-computed examples** (`tests/test_unified_benchmark_evaluation.py`): a 3-row,
   3-class example with NLL = −(ln 0.7 + ln 0.1 + ln 0.5)/3 and Brier = 0.76667; perfect and
   uniform predictions; a zero true-class probability → +∞ with clipped = −ln ε.
2. **Independent reference implementations**: pure-Python loops and scikit-learn
   (`log_loss`, `brier`-by-definition, `accuracy_score`, `f1_score(average=macro/weighted,
   labels=0..14, zero_division=0)`, `average_precision_score`) agree with the evaluator on random data (relative tolerance 1e-13 for NLL and Brier, 1e-12 for AP; `test_metrics_equal_independent_references`).
3. **Historical consistency**: for every historical prediction file the evaluator reproduces
   the stored historical metrics (`historical_vs_corrected_results.csv`), so the repository's
   past numbers and this benchmark use the same definitions.

Tests: 15 evaluator tests + 9 model tests, all passing (`test_results.txt`).
