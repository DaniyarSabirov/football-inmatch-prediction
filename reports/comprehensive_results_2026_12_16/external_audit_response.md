# Response to the external audit of Experiment 10 (findings A1–A7)

Date: 2026-12-16. Scope: independent verification of the seven findings of the external (ChatGPT) audit of
`results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report.tex` (v1.0).

**Ground rules.**
- Each finding was checked against the repository: the code, configurations and stored result files.
- No model was trained or retrained. No final-test data was accessed. No numerical result was changed.
- Two lightweight read-only scripts were written for this response. They only read stored predictions or
  per-match losses:
  - `scripts/verify_a6_inference.py`, which writes `tables/a6_inference_reproduction.csv`;
  - `scripts/verify_a7_paired.py`, which writes `tables/a7_posthoc_paired_comparisons.csv`.
- Paths below are relative to the repository root, unless they start with `tables/` or `scripts/`. Those are
  relative to this directory.

**Verdict scale.**
- CONFIRMED: the finding is correct as stated.
- PARTIALLY CONFIRMED: the finding is correct in part, or correct with a qualification.
- REJECTED: the finding is wrong.
- NOT VERIFIABLE: the finding cannot be checked from the repository.

**Outcome.**
- No genuine implementation or experimental error was found. All findings concern documentation or
  interpretation.
- All stored numbers, and all 8 confirmatory classifications, stand.
- The documentation corrections are collected in `experiment10_errata.md`. The corrected report is
  `Experiment10_Final_Report_v1.1.{tex,pdf}`; the v1.0 original is kept unchanged.

| ID | Topic | Verdict | Effect on results |
|---|---|---|---|
| A1 | LSTM architecture / fusion head | CONFIRMED | none (documentation) |
| A2 | Notation: target index and symbol collisions | CONFIRMED (+1 additional error found) | none (documentation) |
| A3 | Adam vs AdamW | CONFIRMED | none (documentation) |
| A4 | Neural preprocessor fitted on rows including the stopping matches | CONFIRMED as a fact; classified as a limitation, not leakage | none; paired comparisons remain valid |
| A5 | MLR convergence evidence is not a bound | CONFIRMED | none; wording corrected |
| A6 | Reproduction of inference; Bonferroni bounds | CONFIRMED (exact reproduction); Bonferroni accepted as a post-hoc sensitivity analysis only | none; registered rule unchanged |
| A7 | Five interpretive claims | 4 CONFIRMED, 1 PARTIALLY CONFIRMED | none |

---

## A1 — LSTM architecture and fusion head: CONFIRMED

**Claim.** The report's LSTM description does not match the implemented network.

**Report v1.0.** Lines 228–235 say:
- "A 2-layer LSTM with hidden size 64 over the event-type **embeddings**";
- p̂ = softmax(W u_t + b), i.e. a single affine output layer.

**Code.** `src/unified_spatial_experiment9/models_neural.py`, lines 90–108 (class `LSTMFusion`):
- **Input.** Line 102 is `x = F.one_hot(ids, V).float()`. The input is a one-hot vector over V = 16 symbols
  (15 classes + START), oldest first. There is **no embedding layer**.
- **Recurrence.** Line 94 is `nn.LSTM(V, hidden=64, num_layers=2, batch_first=True)`.
  - PyTorch's default inter-layer `dropout=0` applies, so no dropout acts between the LSTM layers.
  - The model is stateless: line 103 calls `self.lstm(x)` with no initial state, so h_0 = c_0 = 0 for each
    window.
- **Read-out.** Line 104 takes `out[:, -1, :]`: h_t is the top-layer output after the current event e_t.
- **Fusion head.** Lines 98–99 are `Linear(d_u, 64) → ReLU → Dropout(0.1) → Linear(64, 15)`. This is a hidden
  layer that the v1.0 formula omits.
- **Static input.** z̃_t is produced by one `SpatialPreprocessor`, fitted on the concatenated spatial and
  temporal columns (`scripts/unified_spatial_experiment9/run_worker.py` line 320, called from
  `scripts/temporal_experiment10/run_worker.py` line 233).
- **Probabilities.** Softmax is applied once, in float64, at inference (`models_neural.py` lines 143–151).
  `model.eval()` disables dropout at inference.

**Correct formulation.** This is the version used in v1.1 and in the comprehensive report:

    h_t = LSTM_2×64( onehot(e_{t−w+1}), …, onehot(e_t) )          (zero initial state)
    z̃_t = φ([s_t ; t_t])                                           (mean imputation + missing indicators + standardisation, column-wise)
    u_t = [h_t ; z̃_t]
    a_t = ReLU(W_1 u_t + b_1),  W_1 ∈ R^{64×dim(u_t)}
    z_t = W_2 · Dropout_{0.1}(a_t) + b_2,  W_2 ∈ R^{15×64}           (dropout active only during training)
    p̂_t = softmax(z_t)

**Remarks.**
- The external auditor wrote u_t = [h_t; s̃_t; t̃_t]. This is mathematically equivalent to [h_t; φ([s_t; t_t])],
  because φ acts column by column: each column has its own mean, its own missing indicator and its own
  standard deviation.
- The temporal block enters **only the fusion head**, not the individual recurrent steps. This is a design
  property, and v1.1 now states it.
- The 6C variant (LSTM-6C, unified benchmark) has **no** fusion hidden layer: z_t = W_out Dropout(h_t) + b_out.
  It is a distinct variant, and the comprehensive report keeps the two variants apart.

**Effect.** Documentation only. The stored predictions come from the implemented network.

---

## A2 — Notation: target index and symbol collisions: CONFIRMED

**Standard.** `docs/mathematical_notation_standard.md` line 19 defines the target as **y_t := e_{t+1}**. The
following v1.0 passages violate the standard or collide with reserved symbols:

| v1.0 line | v1.0 text | Problem | v1.1 correction |
|---|---|---|---|
| 123 | "predicts the class y_{t+1}" | Under y_t := e_{t+1}, y_{t+1} is e_{t+2} | "predicts y_t := e_{t+1}" |
| 201 | −Σ_t log p̂(y_{t+1} \| x_t) | same | −Σ_t log p̂(y_t \| x_t) |
| 175, 182 | z_{t,i} = 1[Δτ_{t,i} = 0] | z_{t,c} is reserved for logits | o_{t,i} ("zero-gap indicator") |
| 199 | β_{c0} | the standard writes the MLR intercept as b_c | b_c |
| 245–254 | T-MARKOV state q_t | q_t is reserved for the HMM hidden state | ζ_t (unassigned in the standard) |
| 283–288 | multiplicity k_{b,j}; summed NLL S_j | k is used for class indices in sums; S denotes spatial | m_{b,j}; Λ_j |
| **688** | "class pair (y_{t−1}, y_t)" | **Not raised by the external audit.** Under the standard this denotes (e_t, e_{t+1}). The statistic is for the (previous, current) pair (e_{t−1}, e_t). Its source is `reports/pre_experiment10_methodology_review_2026-12-15/temporal_data_audit.md` line 54, not the "10A feature cards". | (e_{t−1}, e_t); source corrected |

**Not changed.**
- Historical documents (Exp 8/9 reports) keep their notation. Where the comprehensive report cites them, it
  quotes the SMARKOV state q(s_t) as *historical notation*.
- h_t for the LSTM hidden state is permitted by the standard and stays.

**Effect.** Documentation only. Each number is attached to the correct quantity in the code; only its symbol
was wrong.

---

## A3 — Adam vs AdamW: CONFIRMED

**Report v1.0.** Line 221–222 says "weight decay 10⁻⁴, **Adam** with learning rate 10⁻³".

**Code.** `src/unified_spatial_experiment9/models_neural.py` lines 118–125 (`make_optimizer`), with the
configuration in `configs/unified_spatial_benchmark_experiment9_v1.yaml` line 51 (`optimizer: AdamW`):
- The optimizer is `torch.optim.AdamW`, with two parameter groups:
  - **decayed:** parameters whose name ends in `weight` or whose last name component contains `weight_`. This
    covers all Linear weights, the LSTM `weight_ih_l*`/`weight_hh_l*` and the MLP embedding table;
  - **not decayed:** all biases.
- Settings: β = (0.9, 0.999), ε = 10⁻⁸, η = 10⁻³, λ_wd = 10⁻⁴.

**Why the distinction matters.** "Adam with weight decay" usually means L2-coupled decay (the decay enters the
gradient and is rescaled by v̂). AdamW decouples it. For a decayed parameter θ, at step k:

    g_k = ∇_θ L_batch(θ_{k−1})
    m_k = β_1 m_{k−1} + (1−β_1) g_k ;   v_k = β_2 v_{k−1} + (1−β_2) g_k²
    m̂_k = m_k/(1−β_1^k) ;   v̂_k = v_k/(1−β_2^k)
    θ_k = θ_{k−1} − η ( m̂_k / (√v̂_k + ε) + λ_wd θ_{k−1} )

For non-decayed parameters, λ_wd = 0.

**Notation note.** The decay coefficient is written λ_wd, so that it does not collide with the reserved MLR L2
penalty λ.

**Scope.** The same optimizer was used for the MLP and LSTM in Experiments 9 and 10. Experiment 9 documents it
correctly in its configuration (line 51) and in the code docstring (`models_neural.py` line 19).

**Effect.** Documentation only.

---

## A4 — Neural preprocessor fitted on rows including the stopping matches: CONFIRMED as a fact; a limitation, not leakage

**Verified facts.**
- `scripts/unified_spatial_experiment9/run_worker.py` line 320 is `pre = SpatialPreprocessor(cols).fit(S[tr])`.
- In Experiment 10, `tr = np.isin(canon.match, train_match_ids)`
  (`scripts/temporal_experiment10/run_worker.py` line 222). This is **all outer-training rows**: the fit
  matches **and** the 10% early-stopping matches.
- The stopping matches are a subset of the outer-training matches (`C.stopping_matches`, line 310).
- Lines 311–313 raise `LeakageError` if the fit or stopping matches overlap the outer validation fold.
- The preprocessor estimates, per column, a mean (for imputation and centring), a standard deviation and a
  missing indicator. It uses **no labels**.
- The configuration comment in `configs/unified_spatial_benchmark_experiment9_v1.yaml` line 44 says "phi = …
  fitted on the **fit partition**". This contradicts the code. The code docstring (Exp 10 `run_worker.py`
  line 12: "fitted on the training rows") is correct. The comment is recorded in the errata; the YAML file
  itself is not edited, because it is a registered configuration.

**Classification.**
- **Not leakage with respect to the evaluation.** No outer-validation row and no outer-validation label enters
  any fitted quantity. The reported out-of-fold log losses are therefore unbiased estimates for the fitted
  pipelines, in the sense of the protocol.
- **A limitation of early-stopping independence.** The stopping subset was standardised with statistics that
  include its own feature values (unsupervised: means and standard deviations, about 10% of rows). The
  stopping criterion is therefore not computed on data that is completely untouched by preprocessing. The
  plausible effect is a tiny shift in the selected epoch. This is an inference, not measured: the effect was
  not isolated, and doing so would require retraining, which this task excludes.
- **Paired comparisons are unaffected in kind.** Baseline and +T cells go through the same `fold_neural` code
  path, with the same convention, the same stopping matches and matched seeds. The convention does not differ
  between the arms of any confirmatory comparison.

**Wording in v1.1.** "The neural preprocessor φ is fitted on all outer-training rows, including the
early-stopping matches (unsupervised statistics only). The outer validation fold is never used. This slightly
weakens the independence of the early-stopping criterion; it does not leak validation information."

---

## A5 — MLR convergence: the Exp 8 polish evidence is not a mathematical bound: CONFIRMED

**Report v1.0.** Lines 619–622 say:
- "Newton-polishing such fits changed 𝓛 by ≤ 2×10⁻⁶ nats, 1,500 times smaller than the C2(MLR) effect";
- "Non-convergence cannot plausibly explain the result."

**Evidence.**
- `results/spatial_features_experiment8_2026-12-08/tables/mlr_solver_validation.csv` covers the Exp 8 S-GEO
  fits.
- For H1+S-GEO, |Δ𝓛_val| ≤ 1.65×10⁻⁶ per fold.
- For H5+S-GEO, Δ𝓛_val ranges from −4.48×10⁻⁶ to +2.21×10⁻⁶ per fold.
  - The pooled change is 1.027005 → 1.027004, about 1.7×10⁻⁶.
  - The maximum absolute probability change reaches 0.022.
  - Argmax agreement is ≥ 0.99995.

**Why it is not a bound.**
1. The evidence is **empirical** and concerns **different fits**: the Exp 8 S-GEO fits, not the Exp 10 S+T fits.
   The S+T fits stopped at the 3,000-iteration cap with max|∇| between 2.5×10⁻⁶ and 5.6×10⁻⁶
   (`audit/mlr_convergence.csv`).
2. The per-fold magnitude reaches 4.5×10⁻⁶, not ≤ 2×10⁻⁶. The "≤ 2×10⁻⁶" figure is the pooled value.
3. A guaranteed bound would have to come from strong convexity: F(β) − F* ≤ ‖∇F‖²₂ / (2μ).
   - Here μ ≥ 1/(Cn) ≈ 1.8×10⁻⁷, from the ridge term, with C = 10 and n ≈ 5.5×10⁵ training rows.
   - ‖∇F‖₂ ≤ √d · max|∇F|.
   - With these values the bound is of order 10⁻¹ nats. That is vacuous at the scale of interest.
4. A bound on the training objective gap would not bound the change in **out-of-sample** log loss in any case.

**What remains true.** The C2(MLR) effect, Δ = 0.0030, is about 670 times the largest per-fold polish effect
observed in the analogous Exp 8 fits. Both C2 arms are cap-terminated in the same way. The fold-level deltas
are stable: 0.0028–0.0033, positive in 5/5 folds. This is **empirical support**, not a guarantee.

**Wording in v1.1.** "Non-convergence is unlikely to explain the result (empirical evidence from analogous
Exp 8 fits; no mathematical bound is available)."

---

## A6 — Statistical inference and Bonferroni lower bounds: CONFIRMED (reproduced exactly); Bonferroni accepted only as a post-hoc sensitivity analysis

**Reproduction.** `scripts/verify_a6_inference.py` recomputes every confirmatory statistic independently,
from `final/per_match_delta_confirmatory.csv`:
- the data: 304 matches and 690,147 rows per comparison;
- the resampling: multiplicities from `np.random.default_rng(7).integers(0, 304, (1000, 304))` over the
  sorted match ids, with a ratio-of-sums Δ*_b;
- the statistics: percentile CIs, the two-sided bootstrap p-value and the Holm step-down.

Differences from the stored values:
- max |ΔΔ| = 2.25×10⁻¹⁵;
- max |ΔCI| = 3.8×10⁻¹⁶;
- p_raw = 2/1001 = 0.001998 for all 8 comparisons;
- p_Holm = 8 × 0.001998 = 0.015984 for all 8 comparisons.

**Facts the external audit correctly notes.**
- **p is resolution-limited.** With B = 1000, the smallest attainable two-sided p is 2/1001. All 8 replicate
  sets have **no** replicate ≤ 0, so p_Holm = 0.016 is a ceiling imposed by B, not a measurement of
  strength.
- **Two rules use different intervals.** The registered "practically relevant" rule uses the **unadjusted**
  95% lower bound (> δ = 0.002). The equivalence rule uses the 90% CI (a TOST-style interval).
- **Inference is conditional.** The inference is on fitted models and on the 304 development matches. It
  does not capture refitting variance. Neural seed variability is reported separately: 3 seeds each.

**Bonferroni simultaneous lower bounds.** These were proposed by the external audit and computed here.

| Comparison | Δ | 95% lower bound (registered) | Bonferroni two-sided 1−0.05/8 lower bound | Min bootstrap replicate |
|---|---|---|---|---|
| C1(MLR) | 0.00595 | 0.00555 | 0.00547 | 0.00535 |
| C2(MLR) | 0.00303 | 0.00276 | 0.00267 | 0.00247 |
| C1(XGB) | 0.01841 | 0.01770 | 0.01738 | 0.01727 |
| C2(XGB) | 0.00811 | 0.00765 | 0.00750 | 0.00737 |
| C1(MLP) | 0.01814 | 0.01742 | 0.01708 | 0.01694 |
| C2(MLP) | 0.00636 | 0.00578 | 0.00558 | 0.00538 |
| C1(LSTM) | 0.01436 | 0.01377 | 0.01356 | 0.01327 |
| C2(LSTM) | 0.00472 | 0.00427 | 0.00409 | 0.00382 |

**Verdict on the proposal.** The Bonferroni-adjusted bounds are valid as a **post-hoc sensitivity analysis**.
- **Result.** Every simultaneous lower bound exceeds δ = 0.002. Even the **minimum of the 1000 replicates**
  exceeds δ in all 8 comparisons. The practical-relevance conclusion is therefore robust to familywise
  adjustment of the margin test.
- **Caveat.** The 0.3125% percentile rests on about 3 order statistics with B = 1000, so its Monte-Carlo
  precision is limited. The minimum-replicate check is the more conservative statement.
- **Not adopted into the registered protocol.** The registered confirmatory rule, and its classifications,
  are unchanged. v1.1 reports the Bonferroni bounds in a section labelled "post-hoc sensitivity analysis (not
  registered)".

---

## A7 — Five interpretive claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Temporal features may capture annotation conventions rather than physical dynamics | **CONFIRMED** (as a properly qualified interpretation) | Structural zero gaps exist, e.g. Ball Recovery → Carry has Δτ = 0 in 100% of 22,455 rows. The (e_{t−1}, e_t) pair explains 45.4% of the variance of log(1+Δτ_{t,1}) (`reports/pre_experiment10_methodology_review_2026-12-15/temporal_data_audit.md` line 54). The match clock adds ≈0 once gaps are present (E3: T-CLOCK\|S = −0.00024, 90% CI inside ±δ; `final/descriptive_comparisons.csv` row 16). v1.0 already says "consistent with" and makes no causal claim; v1.1 keeps this. |
| 2 | XGB is numerically best, but superiority over MLP is not necessarily established | **PARTIALLY CONFIRMED** | XGB\|H5+S+T = 0.930558 is the lowest pooled log loss. v1.0 (line 663–664) already makes no ranking claim. **Post-hoc** paired match bootstrap (`tables/a7_posthoc_paired_comparisons.csv`): MLP − XGB = +0.00138 (seed r0, 95% CI [0.00070, 0.00208]), +0.00105 (r1), +0.00076 (r2, CI [0.00006, 0.00143]). The difference is distinguishable from 0 for each seed, so "not established" is too weak. But the 90% CI of every seed lies inside ±δ, so XGB and MLP are **practically equivalent** at the registered margin. The comparison was not registered and is descriptive only. |
| 3 | T-MARKOV H2+T beats MARKOV H5 | **CONFIRMED** | 1.058006 vs 1.066915. Post-hoc paired Δ = 0.00891, 95% CI [0.00799, 0.00985]; 85.5% of matches favour T-MARKOV H2+T. Gaps at w = 2 carry information about events outside the window (consistent with design C: XGB H2+T^(5) beats XGB H5 by 0.0124). |
| 4 | All 24 baselines reproduce Exp 8/9 | **CONFIRMED** | `tests/gate1_baseline_checkpoints.csv`: 24/24 baselines (MLR/XGB/MLP/LSTM × H1/H2/H5 × {∅, S-GEO}) recomputed equal to the published values; max \|diff\| = 2.2×10⁻¹⁶. `gate1_input_verification.json` passes. |
| 5 | T improves all 8 confirmatory comparisons | **CONFIRMED** | All 8 have Δ > 0, p_Holm = 0.016, 95% lower bound > 0.002, 5/5 folds positive and 84–100% of matches improved (`final/confirmatory_comparisons.csv`). Scope: H5 only, and conditional on the fitted models. At w = 1 the temporal effect is ≈0 or negative (MLP/LSTM D_T\|S at H1: −0.0011 / −0.0009). |

---

## Criticisms rejected or qualified

- **None of the seven findings is rejected outright.**
- **A4 as "leakage" is rejected.** It is classified as a limitation of early-stopping independence. No
  validation information enters any fitted quantity.
- **A6, adopting Bonferroni into the confirmatory protocol, is rejected.** It is kept as a labelled post-hoc
  sensitivity analysis. Changing a registered rule after seeing results would itself be a protocol violation.
- **A7(2) is qualified.** "Not established" understates the evidence. Post hoc, XGB < MLP is detectable in all
  3 seeds, but the difference is practically negligible (within δ).

## Additional finding not raised by the auditor

The v1.0 report, line 688, writes the class pair as (y_{t−1}, y_t), attributed to the "10A feature cards".
- The correct form is (e_{t−1}, e_t).
- The correct source is the pre-Experiment-10 temporal data audit.
- The error is in documentation only.
