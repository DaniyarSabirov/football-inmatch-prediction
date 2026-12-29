# Loss functions, training objectives and evaluation metrics — relationships and terminology

Experiment 11, Audit A (part 2). Notation follows `docs/mathematical_notation_standard.md`. Rows are
i = 1, …, n. Each row has a target class y_i ∈ {1, …, K} with K = 15 (code ids are 0-based, c = id + 1), a
predicted distribution p_i = (p_{i1}, …, p_{iK}) on the simplex, and the one-hot vector e_{y_i}. Logits are
z_i ∈ ℝ^K, and softmax(z)_c = e^{z_c} / Σ_k e^{z_k}. Logarithms are natural, so losses are in nats.

Results reference the reconstructions:
- [R-count](reconstruction_count_models.md): count models;
- [R-disc](reconstruction_discriminative_models.md): discriminative models;
- [R-eval](reconstruction_evaluation.md): evaluators.

Numerical checks are in `tests/test_experiment11_model_math.py` and `tests/test_experiment11_metrics.py`.

## 1. One quantity, many names

For one row, the following are **the same number**:

| Name | Definition | Where the name comes from |
|---|---|---|
| multiclass cross-entropy | CE(p_i, y_i) = −Σ_c 1[y_i = c] log p_{ic} = −log p_{i,y_i} | information theory: H(e_y, p) |
| categorical cross-entropy | same, with a one-hot target | Keras `CategoricalCrossentropy` |
| sparse categorical cross-entropy | same, with an integer target | Keras `SparseCategoricalCrossentropy` |
| negative log-likelihood (NLL) of a categorical model | −log P(Y = y_i \| x_i) = −log p_{i,y_i} | statistics |
| log loss (per row) | −log p_{i,y_i} | scikit-learn `log_loss`, forecasting |
| torch `F.cross_entropy(z, y)` | −log softmax(z)_y = `nll_loss(log_softmax(z), y)` | the logits are the input; softmax is applied inside |

Aggregated over rows, the mean is (1/n)Σ_i −log p_{i,y_i} = −(1/n) log Π_i p_{i,y_i}. This is the mean
NLL, and exp(−mean NLL) is the geometric mean of the probabilities given to the observed classes. A
difference Δ𝓛 between two models gives exp(Δ𝓛), the geometric-mean likelihood ratio per row. A
log-loss difference is **not** an accuracy.

**Binary special case.** For K = 2, with y ∈ {0, 1} and p = P(Y = 1):
- **Binary cross-entropy:** BCE = −[y log p + (1−y) log(1−p)].
- **Logistic loss:** with a score f and ỹ = 2y − 1 ∈ {−1, 1}, the loss is log(1 + e^{−ỹ f}). This equals
  BCE when p = σ(f).
- **Link to the multiclass loss:** two-class softmax cross-entropy equals BCE with f = z_1 − z_0.

**One-vs-rest is a different objective.** Summing K independent sigmoid BCEs gives a *different*
objective: its outputs need not sum to 1. **No model in this repository uses it.** Every discriminative
family is a softmax (MLR, XGB `multi:softprob`, MLP, LSTM), and RF averages leaf class frequencies
([R-disc] §1.2, §2.2, §3.2, §4.2). Average precision is a one-vs-rest *metric* (§6); it is not a
training loss.

## 2. Evaluation metrics (what the benchmark reports)

**Strict log loss.**
$$\mathcal L_{\text{strict}}=\frac1n\sum_i -\ln p_{i,y_i}$$
- It is +∞ as soon as one p_{i,y_i} = 0.
- It is pooled over rows, not averaged over folds ([R-eval] §1).
- The number of exact zeros is reported separately.

**Clipped log loss.**
- Each p_{i,y_i} is replaced by max(p_{i,y_i}, ε), **without renormalisation**.
- The repository evaluator uses ε = 2.22·10⁻¹⁶, the float64 machine epsilon. The Exp 11 module uses
  ε = 10⁻¹⁵.
- For every model without zeros the two definitions are identical. A zero row contributes −ln ε / n,
  which is 36.0/n or 34.5/n. The clipped value of a model with zeros therefore depends on an arbitrary
  ε, and it is reported only as a diagnostic.

**Brier score** (multiclass, unscaled).
$$\mathrm{BS}=\frac1n\sum_i\sum_c (p_{ic}-1[y_i=c])^2\in[0,2]$$
It is reported in this form, not divided by K ([R-eval] §3). Two decompositions answer different
questions:
- **Output-class component:** B_c = (1/n)Σ_i (p_{ic} − 1[y_i = c])², so Σ_c B_c = BS. This is the error
  of column c over *all* rows.
- **Target-conditional Brier:** BS|_{y=c} = mean over rows with y_i = c of Σ_k (p_{ik} − 1[k = c])².
  This is the error of the whole vector on the rows whose *actual* class is c. The support-weighted
  average of these values equals BS.

Both are proper scoring rules, so a model that reports its true beliefs minimises them in expectation.
Experiment 11 reports both decompositions per class.

**Accuracy, macro-F1, balanced accuracy and the other decision metrics.** These depend only on the
decision ŷ_i, which is argmax_c p_{ic} unless stated otherwise. They are therefore **not** properties of
the probability estimate alone; they belong to the pair (probabilities, decision rule).

## 3. Training objectives actually used (from the code)

| Family | Parameter estimation | Is it "cross-entropy minimisation"? |
|---|---|---|
| FREQ | p_c = (N_c + 1)/(N + K) | no: this is a smoothed count, the posterior mean under Dirichlet(1) |
| MARKOV H_w | hard back-off over contexts with ≥ 20 rows; each table (C(ctx, c) + α)/(C(ctx) + Kα) | no. For α = 0 each table equals the in-sample CE minimiser of a saturated categorical model of that context, but Lidstone α > 0 and the back-off composite are **not** the minimiser of any single likelihood ([R-count] §2). α is chosen by inner-CV log loss, which is *model selection*, not training |
| SMARKOV / T-MARKOV | the same with a discrete state q | as MARKOV |
| NB / HNB | closed-form class-conditional counts or moments; π_c = N_c/N | no: it maximises the **joint** likelihood p(x, y) under conditional independence, not the conditional likelihood p(y \| x). Only the temperature T of the -T variants is fitted by conditional NLL ([R-count] §4) |
| HMM | Baum–Welch EM, MAP under a Dirichlet(2) prior | no: it maximises the marginal likelihood of the **event sequences**, not the next-event CE |
| RF | CART trees with Gini impurity splits; p = mean of leaf class fractions | no. Gini impurity is an expected 0-1-loss surrogate (the impurity of the Brier family); log loss is used only for candidate / λ selection |
| MLR | sklearn: (1/S)Σ_i s_i CE_i + ‖W‖²_F/(2CS), S = Σ s_i, intercept unpenalised; equivalently C·Σ s_i CE_i + ½‖W‖² | **yes**: penalised conditional CE. s_i are cell multiplicities (frequency weights), not class weights ([R-disc] §1.3) |
| XGB | second-order boosting of Σ_i CE_i + Σ_trees(γ_T T + ½ λ_reg ‖leaf weights‖²); gradient p − e_y, hessian 2p(1−p) | **yes**: a regularised **sum** of CE, minimised greedily, stage-wise, with shrinkage η and a number of rounds chosen by inner CV |
| MLP / LSTM | AdamW on the minibatch **mean** CE, early stopping on the stopping-set NLL | **yes**: an empirical CE with decoupled weight decay and early stopping |

**Regularisation of the neural models: decoupled weight decay is not L2.**
- **Exact L2:** adds ½λ‖θ‖² to the loss, so the gradient becomes ∇CE + λθ, which Adam then rescales by
  its adaptive step.
- **AdamW (used here):** applies θ ← θ − η·update(∇CE) − ηλθ *outside* the adaptive scaling.
- The two coincide only for plain SGD, up to rescaling λ.

The MLP and LSTM therefore have **no explicit L2 term in their objective** ([R-disc] §4.3). "Weight
decay 1e-4" must not be written as "L2 penalty λ = 1e-4".

**Penalty scale depends on the loss normalisation.**
- **sklearn:** scaling every sample weight by a constant c at fixed C is exactly equivalent to replacing
  C by cC. This is verified in `test_sklearn_sample_weight_scale_equals_C_scale`.
- **XGBoost:** the loss is a **sum**, so λ_reg and `min_child_weight` act against the total hessian mass;
  doubling all weights halves their relative effect.
- **torch:** `F.cross_entropy(weight=w)` with mean reduction divides by Σ_i w_{y_i} of the minibatch, not
  by the batch size B. This is verified in `test_torch_weighted_cross_entropy_normalisation`.
- **Consequence:** class weights must be **normalised** (Experiment 11 uses mean weight 1 over the
  training rows). Otherwise a "weighting" experiment also changes the effective regularisation.

## 4. Weighted cross-entropy, prior shift and cost-sensitive decisions

**Weighted CE.** With class weights w_c > 0, the objective is
$$\mathcal L_w=\frac{1}{Z}\sum_i w_{y_i}\,(-\log q_{i,y_i}),$$
where Z is n, Σ_i w_{y_i} or 1, depending on the estimator (§3).

**Population minimiser.**
- Take a model class rich enough to represent any conditional distribution, infinite data, and no
  regularisation.
- Minimising E[w_Y (−log q(Y | x))] pointwise in x means minimising −Σ_c w_c p(c | x) log q_c subject to
  Σ_c q_c = 1. The Lagrange condition gives
  $$q(c\mid x)=\frac{w_c\,p(c\mid x)}{\sum_k w_k\,p(k\mid x)} .$$
- The weighted model therefore learns a **prior-shifted** version of the true conditional distribution.
- **Inverse (prior correction):** p(c | x) ∝ q(c | x)/w_c.
- **Exact case:** the identity holds exactly for a *saturated* model, i.e. a free distribution per
  context, which is the H1 case. `test_weighted_saturated_model_is_a_prior_shift_and_prior_correction_inverts_it`
  verifies it to 10⁻⁵ with sklearn.
- **Where it can fail:** for a restricted or misspecified model (MLR with an additive history), with
  finite data, early stopping, regularisation, or with trees whose splits depend on the weights, q is
  **not** guaranteed to be w·p. Weighting can then change the *fit itself*, i.e. which features the model
  resolves well. Whether this improves or degrades the corrected p is an empirical question. The pilot
  tests it (arms w0.5 and w1.0, raw and prior-corrected).

**Undersampling.** Keeping each training row of class c with probability ρ_c gives the training
distribution p_ρ(c | x) ∝ ρ_c p(c | x): the same prior shift, with weights ∝ ρ_c. The cost is the
discarded data. Uniform oversampling by integer factors is equivalent to integer weights. Neither creates
new information.

**Decision theory.**
- With a cost matrix C[a, k] (the cost of deciding a when the truth is k), the Bayes decision is
  argmin_a Σ_k C[a, k] p(k | x).
- For miss costs C[a, k] = m_k·1[a ≠ k], the decision is argmax_a m_a p(a | x).
- **The argmax of a perfectly weighted model is the same as a cost-sensitive decision on the unweighted
  model with m_c ∝ w_c.** Experiment 2's `cost_sensitive.py` implements m_k = min(cap, (π_max/π_k)^γ)
  ([R-eval] §8).
- **Special cases:**
  - m_c = 1 gives argmax, which maximises expected **accuracy**;
  - m_c ∝ 1/π_c gives argmax p(c | x)/π_c ∝ p(x | c), the maximum-likelihood class, which maximises
    expected **balanced accuracy** when p is calibrated;
  - no fixed reweighting maximises **macro-F1** in general, because F1 is not a sum of per-row costs. Its
    optimal per-class thresholds must be fitted.
- **Consequence for interpretation:** if weighted training only reproduces the decisions of
  argmax_c w_c p_c on the unweighted model, then it adds nothing to the decision layer. It also costs
  log loss, unless its probabilities are prior-corrected.

**Decision scores are not probabilities.** The score s_c = w_c p_c (or log p_c + b_c) is used only for
the decision. Its renormalisation q is a valid distribution, but it is **not** an estimate of
P(Y = c | x) under the natural class distribution. Its log loss on natural-distribution rows is
therefore expected to be worse (§2 of `posthoc_decisions.py`, "rebalanced").

## 5. Other candidate losses (theory only, unless run in the pilot)

| Candidate | Definition | Proper? | Effect on p |
|---|---|---|---|
| Effective-number class-balanced loss (Cui et al., 2019) | w_c ∝ (1−β)/(1−β^{n_c}) | weighted CE: proper for q (above), not for p | prior shift with weights between 1 and 1/n_c. With n_c in the thousands and β = 0.9999, the weight ratio Pass:50/50 is about 1:18, close to the frequency weight with γ ≈ 0.47 (`(n_Pass/n_5050)^γ = 18` gives γ = ln 18 / ln 496 ≈ 0.47) |
| Focal loss (Lin et al., 2017) | −(1−p_y)^{γ_f} log p_y | **not** proper: the minimiser of the expected focal loss is not p | pushes probabilities toward less confident values, depending on the class mix. It needs calibration before its probabilities are interpreted (pilot arm focal2) |
| Logit adjustment (Menon et al., 2021) | CE on z + τ log π | proper for the adjusted model | the same prior shift as weighting, applied as an additive logit offset. At inference it is equivalent to the post-hoc rule log p − τ log π (pilot: post-hoc `prior_power`) |
| Temperature / bias calibration | p' = softmax(log p / T) or softmax(log p + b) | fitted by NLL, so it improves log loss in expectation if the miscalibration is of that form | T changes confidence; b changes the per-class marginals ("prior correction" learned from data) |

## 6. Average precision

AP_c = Σ_m (R_m − R_{m−1}) P_m, computed over the distinct thresholds of the scores p_{·c}, one class
against the rest. This is identical to scikit-learn and is verified with ties in
`test_average_precision_matches_sklearn_with_ties`.
- AP depends only on how column c **ranks** the rows. It is invariant to any strictly increasing
  transformation of p_{·c}.
- It is therefore invariant to decision rules, which do not change p.
- It is **not** invariant to temperature or bias calibration, because those maps mix columns through
  the softmax normalisation.

## 7. Zero probabilities and numerical conventions

| Family | Can a saved probability be exactly 0? | Observed true-class zeros (Exp 11 scan of all 410 cells) |
|---|---|---|
| FREQ, MARKOV, SMARKOV, T-MARKOV, NB, HMM | no (α > 0 or pseudo-counts) | 0 |
| MLR, XGB, MLP, LSTM | only if a float64 logit gap exceeds ≈745 nats (not observed) | 0 |
| HNB-hist(-T) | no | 0 |
| HNB-gauss(-T) | yes: a Gaussian log-density with a variance floor can give gaps above 745 nats | 6–8 rows (HNB-gauss) and 2 rows (HNB-gauss-T) in the cells that contain S-VIS |
| RF-orig (Exp 9), RF-H5 (Exp 7, three seeds) | yes: a leaf class fraction of 0 in every tree | 1–1,078 rows per cell (23 of 31 Exp 9 cells), 1–2 rows (Exp 7) |

All probability matrices are float64. Row sums deviate from 1 by at most 1.9·10⁻¹⁵ across all 410 cells
(the maximum is in `unified RF__mix_uniform|H5`; see `audit_data/oof_cell_inventory.csv`).
