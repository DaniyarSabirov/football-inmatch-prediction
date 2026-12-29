# Main Task B — root-cause assessment of the observed model behaviour

Experiment 11, 2026-12-28.

**Observation to explain.** The models predict Pass and Carry far more often than they occur. The argmax share is
91–100 %, against 73.2 % actual. Most minority classes are rarely or never predicted.

**Evidence sources.**
- `../behaviour/behaviour_report.md` (B)
- `information_and_overfitting_report.md` (I)
- `../pilot/pilot_report.md` (P)
- `../audit_math/math_audit_report.md` (A)
- `../audit_data/dataset_cv_audit_report.md` (D)

**Confidence scale.** High = several independent lines of evidence agree, with controlled tests. Moderate =
consistent evidence without full isolation. Low = weak or indirect evidence.

## Summary

| # | Hypothesis | Verdict | Confidence |
|---|---|---|---|
| H2 | Genuine transition structure explains the Pass/Carry predictions | **supported** (main explanation at H1; large part throughout) | high |
| H6 | Decision rule (argmax) produces the class-frequency distortion | **supported** (mechanism of the distortion) | high |
| H4 | Insufficient predictive information for several classes | **supported** for Dribble, Miscontrol, Dispossessed, Interception, Foul Committed, 50/50; partly for Pressure | moderate–high |
| H1 | Class imbalance prevents learning of minority classes | **not supported in the tested settings**; the results are consistent with imbalance acting mainly through the decision rule, and no benefit of re-weighted training over a post-hoc prior shift was detected (errata X4) | moderate (MLP: 5 folds, one candidate, one seed, γ ∈ {0.5, 1}; XGB: 2 folds) |
| H3 | Current-event dependency is excessive | **partly**: e_t is the dominant and legitimately most informative variable, but flexible models do use context; the count models cannot | moderate |
| H5 | Overfitting from more features | **no evidence of harmful overfitting** for MLR, XGB, MLP, LSTM in the tested ranges; open for RF-mix, which gets worse with some added features (errata X5); finite-sample sparsity for discretised count chains at H5 | moderate |
| H7 | Model assumptions (NB family) | **supported** for NB/HNB (and the HMM zone emission) | high (for the symptom), moderate (for the cause) |
| H8 | Implementation or evaluation error | **not supported** for any benchmark number; one CI-flag bug in a historical RF diagnostic; documentation inconsistencies | high |

Multiple causes act together:
1. The data's conditional distribution is genuinely Pass/Carry-dominated (H2).
2. The argmax rule turns this into near-exclusive Pass/Carry labels (H6).
3. Where the features separate a class only weakly, a decision rule can raise recall only at low precision (H4).

## H1 — Class imbalance (frequent classes dominate the training objective)

**Supporting evidence.**
- 40 % / 33 % of targets are Pass / Carry, and 11 classes each have below 1.6 %.
- Minority recall is low (B §2).
- Weighted training raises macro-F1 and balanced accuracy strongly (MLP\|H5+S+T, γ = 0.5: macro-F1
  +0.077 [+0.075, +0.079], balanced accuracy +0.146).

**Contradictory evidence.**
1. **The probabilities are not biased against minority classes.** Mean predicted probability ≈ actual frequency
   for every class (B §1). The mean classwise ECE is ≤ 0.001 for XGB/MLP, with a per-class maximum of 0.005
(Carry, XGB|H5+S+T). This shows the absence of a
   prior bias, not that the classes were learned: FREQ, which uses no input, is also calibrated per class. The
   evidence of learning is the discrimination (point 5; errata X4).
2. **No decision benefit of weighted training over a post-hoc prior shift was detected.**
   - The macro-F1 of the weighted MLP's argmax is not distinguishable from that of the post-hoc rule
     argmax p/π^γ applied to the *unweighted* model (the row-level decisions were not shown to be equal): macro-F1 difference −0.0002 [−0.0020, +0.0014] at H5+S+T,
     +0.0002 [−0.0013, +0.0019] at H5 and 0.0000 at H1, all for γ = 0.5.
   - At γ = 1 weighted training is **worse** than the post-hoc rule: macro-F1 −0.004 to −0.010, CIs exclude 0.
3. **Weighting slightly damages the learned conditional distribution.**
   - After exact prior correction, the weighted model's probabilities are worse than the unweighted ones:
     +0.0067 [+0.0061, +0.0073] nats at γ = 0.5 and +0.032 at γ = 1 (H5+S+T); +0.0012 and +0.0088 at H5.
   - At H1 (saturated model) the correction recovers the unweighted model to 0.0000 [−0.0003, +0.0004], exactly
     as the theory predicts (A, `test_weighted_saturated_model_is_a_prior_shift_and_prior_correction_inverts_it`).
4. **Undersampling and focal loss give no discrimination gain.** Majority undersampling, after prior correction,
   is +0.0009 nats worse. Focal loss (γ = 2) is +0.068 nats worse in NLL for +0.004 macro-F1.
5. **Discrimination for minority classes grows with information, not with re-weighting.** Shot AP goes from
   0.077 to 0.42 with S-GEO.

**Conclusion (reworded, errata X4).** In the tested settings there is no evidence that the imbalance prevents the
flexible models from learning the minority classes: their discrimination grows with information, and re-weighting the
loss did not improve it. This does not exclude an effect under other weightings, tuning or architectures. The results
are consistent with imbalance acting mainly **through the decision rule**: with a 40 % / 33 % prior, argmax rarely selects a 1 % class even when its probability is
several times its prior.

**Remaining uncertainty.**
- The pilot uses the fixed MLP candidate, γ ∈ {0.5, 1} and one seed.
- XGB, on 2 folds only (P §4), agrees:
  - weighted vs post-hoc macro-F1 is −0.0024 (γ = 0.5) and +0.0038 (γ = 1), i.e. residuals of opposite sign;
  - prior-corrected NLL is +0.0061 / +0.022;
  - macro AP falls.
- Re-tuning the hyperparameters under weighting could change the size of the small discrimination loss, but it
  cannot create the large F1 effect, which the post-hoc rule already reaches at zero cost in log loss.

## H2 — Genuine football transition structure

**Supporting evidence.**
- Under the *population* conditional P(next | current), the mode is Pass or Carry for **all 15 current classes**.
- An oracle H1 argmax predicts only Pass and Carry, with recall 0 for the other 13 classes (B §5.1).
- Every family's H1 behaviour (accuracy 0.6505, 2 predicted classes) equals this oracle decision.
- The model-implied transition rows match the empirical rows (TV ≤ 0.003 for the frequent current classes).

**Contradictory evidence.** With more context, 0–6 classes are still never predicted, so H2 alone does not
explain everything at H5+S+T. There, H4 and H6 complete the picture.

**Confidence:** high.

## H3 — Excessive current-event dependency

**Supporting evidence.**
- e_t alone accounts for 0.438 of the 0.666 nats gained by the best model (66 %).
- Removing e_t costs 0.376 nats (H5) and 0.185 nats even with S+T (I §3).
- Count models gain little from longer history: MARKOV H2 → H5 −0.0009, and the discretised chains get worse.

**Contradictory evidence.**
- Flexible models gain a further 0.2 nats beyond H1: lags 0.107, S + T 0.121.
- The number of distinct predictions per current class rises from 1 to 3–12.
- Gains concentrate where football logic suggests: after Pressure from history, after Duel and Dribble from space.
- "Without e_t" configurations still contain about 71 % of e_t's entropy through proxies, so the current event's
  share cannot be removed cleanly.

**Conclusion.** Heavy reliance on e_t is warranted by the data, not a defect. The count families' limited use of
context is a finite-sample estimation limitation (H5, sparsity).

## H4 — Insufficient predictive information

**Supporting evidence.** Even in the best model (XGB|H5+S+T):
- **AP below 0.16:** Dribble 0.15, Miscontrol 0.11, Dispossessed 0.13, Interception 0.06, Foul Committed 0.08,
  50/50 0.015 (prevalence 0.0008).
- **The true class is rarely in the top 2:** fewer than 30 % of these classes' rows.
- **50/50 is ranked well above chance but is not usable for decisions** (errata X6): AUC 0.953, AP 0.0149 = 18 × its
  prevalence, but the largest p is 0.27 and argmax recall is 0.
- **Pressure** has 13 % recall, with 21 % of all errors being Pressure → Pass. The snapshot shows *where* the
  opponents are, but not whether the next annotated record is an opponent's pressure or the team's own action.
- **The confident errors** (examples C5) are Pressure events with no opponent within 16–18 m. Such information
  is not available to the model.

**Contradictory evidence.** S-GEO lifted several classes substantially: Shot, Clearance, Duel, Block. The ceiling
depends on the features.

**Required tests (proposed).**
- Feature additions targeting the Pass/Carry/Pressure ambiguity: possession-team context, which is allowed if
  causal, and the direction of play.
- Per-class learning curves.

**Confidence:** moderate–high.

## H5 — Overfitting

See I §4.
- **No evidence of harmful overfitting** for MLR, XGB, MLP and LSTM. The validation loss is lowest for the richest
  configuration, the tested regularisation changes had no measurable effect, and the validation loss still falls
  between 50 % and 100 % of the training matches. A train–validation gap exists and grows with the features (XGB|H5+S:
  0.066 nats). RF-mix is worse with some added features; the cause was not isolated (errata X5).
- **Supported as sparsity-driven estimation error** for SMARKOV, T-MARKOV and ST-MARKOV at H5 (+0.005 to +0.025
  vs H2).

**Confidence:** moderate–high.

## H6 — Calibration or decision-rule effects

**Supporting evidence.**
- **Calibration is already good.** For XGB, MLP, MARKOV and MLR, temperature or bias calibration changes NLL by
  ≤ 0.0001 nats (B, posthoc).
- **The decision rule changes everything else.** The post-hoc rules move the decision metrics with the
  probabilities unchanged (XGB|H5+S+T):

  | Decision rule | Macro-F1 | Balanced accuracy | Accuracy | Pass + Carry share |
  |---|---|---|---|---|
  | argmax | 0.236 | 0.216 | 0.684 | 91 % |
  | p/π^0.5 | 0.310 | 0.355 | 0.636 | 71 % |
  | macro-F1-fitted weights (cross-fitted) | 0.319 | — | — | — |

- **Near-misses:** about 50 % of the errors have the true class ranked second.

**Contradictory evidence.** No decision rule can recover classes that are not ranked high (H4).

**Conclusion.** The *frequency* distortion is a decision-rule effect. The *quality ceiling* is an information
effect.

**Confidence:** high.

## H7 — Model-specific assumptions (NB family, HMM)

**Supporting evidence.**
- NB is the only family worse with more history: +0.12 nats from H1 to H5, every match worse.
- NB has biased mean probabilities, 10 % of rows confidently wrong, and ECE 0.11.
- HNB with S-GEO is +2.8 nats worse; temperature T ≈ 5 is needed.
- S-GEO contains exact duplicate columns (D), so the naive product counts identical evidence two or more times.
- The HMM zone emission degrades every metric.

**Contradictory evidence.** None against the symptom.

**Remaining uncertainty.** No ablation has isolated the cause yet: de-duplicated features, or a
correlation-aware NB.

**Confidence:** high for the symptom, moderate for the mechanism.

## H8 — Implementation or evaluation problems

**Supporting evidence for problems.**
- One implementation error: the CI helper maps −∞ to +∞, changing one flag in a historical RF diagnostic (A2).
- Several documentation inconsistencies (D1–D31).
- An undocumented HMM training population.
- A degenerate HNB-gauss α selection.

**Contradictory evidence (strong).**
- An independent raw-data rebuild reproduces all 690,147 rows, targets and histories.
- 410/410 stored cells verified: coverage, hashes and validity.
- Every reported strict NLL was reproduced to 1e-6 by an independent metric implementation.
- The pilot reproduced MLP (3 configurations) and XGB (H5+S+T) folds **bitwise**.
- No future leakage in the temporal features (raw recomputation).
- Final-test isolation is verified.

**Conclusion.** The benchmark numbers are not artefacts.

**Confidence:** high.
