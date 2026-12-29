# Independent Audit A — mathematical correctness (synthesis)

Experiment 11, 2026-12-28.

## Procedure

1. **Reconstruction from code only.** The formulations were reconstructed from source code and configurations,
   without reading the documentation. Three independent readers covered count models, discriminative models and
   evaluators:
   - `reconstruction_count_models.md`
   - `reconstruction_discriminative_models.md`
   - `reconstruction_evaluation.md`
2. **Comparison with the documentation.** Only afterwards were the reconstructions compared with the existing
   documentation: `documentation_consistency.md`, findings D1–D31.
3. **Theory.** `loss_functions_and_objectives.md` covers the loss equivalences, training objectives versus metrics,
   weighted CE, prior shift and decision theory.
4. **Verification.** Every claim used below was checked by me against the code, and the key identities are pinned
   by reference tests:
   - `tests/test_experiment11_model_math.py` (7 tests);
   - `tests/test_experiment11_metrics.py` (7 tests).

   All 14 pass. In addition, the 410 stored OOF cells were re-scored with an independent metric implementation
   (`src/experiment11/metrics.py`), reproducing every reported strict log loss to 1e-6.

## 1. Model families as implemented

Every family produces a 15-class distribution. The target is the next canonical event; the evaluation metric is
the pooled strict NLL. Class weighting is **absent in every family** (verified by a full search of `src/` and
`scripts/`; the only `sample_weight` uses are cell multiplicities that reproduce the row-level objective exactly).

| Family | Input | p(c \| x) | Parameter estimation / training objective | Regularisation / smoothing | Exact zeros possible? | Hyperparameters chosen by |
|---|---|---|---|---|---|---|
| FREQ | none | (N_c + 1)/(N + K) | closed-form smoothed counts | Lidstone α = 1 | no | fixed |
| MARKOV H_w | suffix contexts of H_w (START is a symbol) | hard back-off: longest context with ≥ 20 training rows, (C + α)/(C_ctx + Kα); then e_t; then FREQ | closed-form counts; **not** CE minimisation (the composite maximises no single likelihood) | Lidstone α; n_min = 20 | no | α by nested inner CV (H1 0.3; H2/H5 0.1) |
| SMARKOV / T-MARKOV / ST-MARKOV | (suffix, discrete state q) | same back-off with q; then history-only chain | as MARKOV | as MARKOV | no | α by nested inner CV |
| HMM (8 states) | window H_w (+ zone at the last position) | forward filter over the window, then one-step prediction | Baum–Welch EM, MAP under Dirichlet(2): marginal sequence likelihood, **not** next-event CE | pseudo-count 1 | no | nothing tuned; 1 seed; 200-iteration cap reached |
| NB | e_t and lags as categorical | π_c Π θ_{j,x_j,c}, normalised | joint generative likelihood under conditional independence | Lidstone α on the likelihoods | no | α by nested inner CV |
| HNB-hist / -gauss (−T) | NB + one factor per S column (histogram or Gaussian) | normalised product; −T: softmax(z/T) | joint likelihood; **only T** is fitted by conditional NLL | α; variance floor 1e-3 × pooled variance | **gauss: yes** (S-VIS cells) | α by inner CV (degenerate when all α give +∞); T on inner OOF |
| MLR | one-hot H_w + standardised S/T with missing indicators | softmax(Wx + b) | (1/S)Σ s_i CE_i + ‖W‖²/(2CS), intercept unpenalised (≡ C·ΣCE + ½‖W‖²) | L2 via C | no (float64) | unified: nested C; Exp 8–10: C = 10 fixed |
| RF-orig / RF-mix | one-hot H_w + raw S | mean of leaf class fractions; mix: (1−λ)p + λπ_Laplace | CART with Gini impurity, **not** CE | min leaf 20, √d features, 200 trees; λ for mix | **orig: yes** | Exp 7 / unified: 8 candidates (strict rule); Exp 9: fixed candidate, λ by OOB |
| XGB | one-hot H_w + raw S/T (NaN native) | softmax(base + Σ trees) | stage-wise 2nd-order boosting of the **sum** of CE + Σ(½λ‖w‖²) | reg_lambda, min_child_weight (hessian units, h = 2p(1−p)), η, colsample | no | Exp 5: random search; **Exp 8–10: θ_A fixed**, rounds by pooled inner curve |
| MLP | one-hot H_w + standardised S/T | softmax of logits (float64) | minibatch **mean** CE, AdamW | **decoupled** weight decay 1e-4 (not an L2 term in the loss); dropout 0.1; early stopping | no | unified: 8 candidates; Exp 9/10: candidate F fixed |
| LSTM-fusion / LSTM-6C | 16-symbol one-hot sequence (+ S/T) | softmax of the head on [h_t; Z] (6C: linear head on h_t) | as MLP | as MLP | no | as MLP |

## 2. Loss terminology (summary of `loss_functions_and_objectives.md`)

- **One per-row quantity, many names.** Multiclass, categorical and sparse categorical cross-entropy, the
  categorical NLL, the per-row log loss and torch `cross_entropy(logits)` are the same number, −log p_y.
- **Binary losses.** Binary cross-entropy and the logistic loss are its K = 2 case.
- **One-vs-rest is different.** One-vs-rest sigmoid BCE is a different objective, and no model here uses it.
- **Strict and clipped log loss.** Both are evaluation metrics: pooled over rows, natural log.
  - The strict loss is +∞ on any true-class zero.
  - The clipped loss uses max(p_y, ε) **without renormalisation**, with ε = 2.2e-16 in the repository evaluator.
- **CE training versus CE evaluation.** CE is the *training objective* only for MLR, XGB, MLP and LSTM (and for
  the HNB temperature). The count models, HMM and RF are *estimated* differently. For those, log loss is only an
  evaluation metric and a model-selection criterion.
- **Weighted CE** learns q ∝ w·p in the population limit, and prior correction q/w inverts this exactly for a
  saturated model (test-verified). The argmax of q equals the cost-sensitive decision argmax w_c p_c on the
  unweighted model.
- **Normalisation matters.** sklearn scales the penalty with Σ weights (test-verified: scaling all weights by c
  equals C → cC). torch weighted `mean` divides by Σ w_{y_i} (test-verified). XGBoost sums. Class weights must
  therefore be normalised (mean 1) to keep regularisation comparable.

## 3. Findings and classification

| # | Finding | Classification | Effect on reported numbers |
|---|---|---|---|
| A1 | All model formulas, objectives and evaluators match the code-level reconstruction; NB ≡ sklearn CategoricalNB; MARKOV back-off ≡ hand counts; HMM filter ≡ brute force; strict / clipped NLL, Brier, F1, AP ≡ hand / sklearn | correct and verified | none |
| A2 | `percentile_interval` (`src/unified_benchmark/evaluation.py:177-189`) returns +∞ for a −∞ endpoint. 5 rows of the unified `statistical_comparison.csv` (RF remedies vs unsmoothed RF\|H5) have the inverted interval (+inf, x) instead of (−inf, x); one `ci_excludes_zero` flag is wrong (`RF\|H5 reselect_mix1e-6`: should be True). Exp 8–10 are not affected | **implementation error** (documented here; historical code NOT modified, per project rules) | one CI flag in a historical RF diagnostic |
| A3 | Exp 8–10 use a fixed a-priori candidate (XGB θ_A, MLR C = 10, MLP/LSTM candidate F); only rounds / epochs are data-selected. The documents do not claim otherwise (D28), but "nested inner CV for hyperparameters" in the canonical rules is satisfied only in this restricted sense | documentation / protocol clarification | none |
| A4 | MLR\|H1 ≡ MARKOV\|H1 holds only in the limit C → ∞, α → 0 (Δ𝓛 = 2.45e-6 observed); the comprehensive report says the two "coincide" (D13) | documentation inconsistency | none |
| A5 | XGB: the loss is a sum, not a mean (D4); `base_score` = class-frequency vector used as raw margins, not log-priors (D9, D10); `min_child_weight` is a hessian sum, not a sample floor (D11) | documentation inconsistency | none |
| A6 | Neural models: AdamW decoupled weight decay is correctly named in the configs; it must not be called an L2 penalty | correct (terminology rule) | none |
| A7 | HMM: trained on all events of the training matches, including non-360 events; MAP objective; all 10 distinct EM fits hit the iteration cap; Exp 9 limitations misstate the stopping rule (D15, D16) | protocol deviation (exploratory family) + documentation inconsistency | HMM numbers are labelled exploratory; no conclusion depends on them |
| A8 | HNB-gauss: α "selection" is degenerate in S-VIS cells (all α → +∞); grid edges hit (D30); exact duplicates in S-GEO (verified, Audit B) make the NB product over-count evidence | implementation inconsistency (selection) + modelling issue | HNB cells are exploratory and already reported as failing |
| A9 | RF: the strict selection rule is biased toward shallow, zero-free forests; two different "prior mixtures" (unified R3 vs Exp 9 RF-mix); Exp 9 λ chosen on non-grouped OOB rows (D29) | methodological flaw (known; diagnosed in the unified audit) + unresolved | RF-orig rows are +∞ by design; RF-mix rows are finite |
| A10 | T-MARKOV: 6 state levels in code vs 5 in the config (6th = START, redundant); the "+T" label means one binned variable, not T_w (D19–D21) | documentation inconsistency | none; experiment 11 labels it T-MARKOV [T-DISC] |
| A11 | Bootstrap p-values: (1+#)/(B+1) only in Exp 10; Exp 8/9 use 2·min(share), which can be 0 (D1, D2) | documentation inconsistency | none for point estimates; Exp 8/9 p = 0 should read p < 0.002 |
| A12 | ECE: three binning conventions (10-bin; 15-floor; 15-right-closed); experiment 11 uses 15 right-closed throughout and never compares ECE across conventions | correct with caveat | none |
| A13 | "order-(w−1)" wording in historical docs and code docstrings (D5, D6), not listed in `docs/errata_2026-12-15.md` | documentation inconsistency | none |

No **mathematical error that changes a reported benchmark number** was found. The single implementation
error (A2) affects one confidence-interval flag in a historical RF diagnostic.

**Proposed errata (not yet applied; requires approval because they touch historical documents):** add A2, A4,
A5, A7, A10, A11 and A13 to a new `docs/errata_2026-12-28.md`. Do not edit the historical reports.
