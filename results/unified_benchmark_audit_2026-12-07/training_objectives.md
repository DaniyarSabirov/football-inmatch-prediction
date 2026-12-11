# Training objectives

For all discriminative families the per-row loss is the **categorical cross-entropy**
`ℓ(p, y) = −log p_y` (natural log), i.e. the negative log-likelihood of a categorical
distribution. What differs between families is (i) the model class, (ii) the regulariser and
(iii) the optimiser and its stopping rule. Hyperparameters are always chosen by the **strict
pooled inner-CV log loss**, never on the outer fold.

| Family | Fitted objective (on outer-training rows) | Regulariser / smoothing | Optimiser | Selection |
|---|---|---|---|---|
| FREQ | closed form: posterior mean of Dirichlet(1)–categorical | α = 1 pseudo-count per class | — | none |
| MARKOV | closed form: per-context posterior mean (Dirichlet(α)) = additively smoothed MLE | α pseudo-counts; back-off when `C(ctx) < 20` | — | α ∈ {0.01…10} |
| NB | closed form: MLE of π, Lidstone(α) MLE of θ (generative likelihood `Σ log P(x, y)`, **not** the conditional likelihood) | α | — | α ∈ {0.01…10} |
| MLR | `(1/N) Σ −log softmax(Wφ+b)_y + ‖W‖²/(2CN)` | L2 on W (not b) | Newton–Cholesky, tol 1e-10, ≤ 500 it. | C ∈ {1e-4…1e4} |
| XGB | `Σ −log softmax(z)_y + Σ_trees (γT + ½λ‖leaf‖²)`, greedy second-order boosting | λ (`reg_lambda`), depth, min child weight, column subsampling, early stopping | boosting, η | 20 random candidates; rounds by inner early stopping |
| MLP | `(1/n_B) Σ_batch −log softmax(z)_y` | AdamW decoupled weight decay on weight matrices; dropout; early stopping on a 10 % match-level stopping subset | AdamW, batch 512, ≤ 60 epochs, patience 5 | 8 candidates |
| LSTM | as MLP | as MLP | as MLP | 8 candidates |
| RF | each tree greedily minimises **Gini impurity** (not cross-entropy) on a bootstrap sample | depth, min leaf size, `max_features`, averaging of 200 trees | CART growth | 8 candidates; strict inner log loss (+∞ allowed) |

## Remarks

1. **Cross-entropy, log loss, NLL.** For one-hot targets, the cross-entropy between the empirical
   label distribution and the model, the multinomial negative log-likelihood and scikit-learn's
   `log_loss` are the same quantity (`log_loss_and_likelihood.md`).
2. **MLR penalty scaling.** scikit-learn 1.9 divides the data term by `N = Σ sample_weight` and
   uses `l2_reg_strength = 1/(C·N)`, so `J = mean NLL + ‖W‖²/(2CN)`; multiplying by `N` gives the
   textbook `Σ NLL + ‖W‖²/(2C)` (same minimiser). `λ = 1/C` in the "sum" convention.
   Because the penalty is divided by `N`, the same `C` regularises an inner-CV fit (≈ 3/4 of the
   outer-training rows) slightly more strongly *per row* than the refit — standard and
   negligible at the chosen C = 10.
3. **Generative vs discriminative.** NB, MARKOV and FREQ maximise a (smoothed) *joint* or
   *conditional-table* likelihood in closed form; for MARKOV and FREQ this coincides with the
   conditional likelihood of the target given the context (each context is fitted separately),
   for NB it does not (the independence assumption couples the positions).
4. **RF does not minimise log loss** at all. Its probabilities are leaf frequencies; zero
   frequencies are therefore possible and are not penalised during training. The log loss
   enters only through model *selection*.
5. **Early stopping uses training matches only.** MLP/LSTM stopping subsets are 10 % of the
   fit's training matches (`stopping_split`, seed-derived), never outer-validation matches.
   XGBoost's early stopping uses the inner validation fold during selection; the refit uses the
   selected number of rounds.
6. **No class weighting** in any family: all objectives target calibrated conditional
   probabilities under the empirical class distribution.
