# Research Task D and Stage 5 — candidate methods for class imbalance, and the exploratory pilot

Experiment 11, 2026-12-28. **Status: EXPLORATORY.**

- **Registration.** The pilot was registered before any run in `configs/experiment11_pilot_v1.yaml`. Deviations
  are in `../decision_log.md`.
- **Scope of the evidence.** All numbers are out-of-fold development estimates on the canonical population.
  Parameters of the post-hoc methods were fitted on the other four folds (cross-fitting).
- **Status of the conclusions.** These results *inform* the choice of direction. They are **not** independent
  confirmation of any method.

**Data.**

| Script | Outputs |
|---|---|
| `scripts/experiment11/evaluate_pilot.py` | `pilot_metrics.csv`, `pilot_per_class.csv`, `pilot_comparisons.csv` (paired match bootstrap, B = 1000), `pilot_proxy.csv`, `pilot_learning_curve.csv` |
| `scripts/experiment11/posthoc_decisions.py` | `../behaviour/posthoc_*.csv` |

## 1. Why the pilot was designed this way

The diagnosis comes first (`../hypotheses/root_cause_assessment.md`). It found calibrated probabilities, a
decision-rule distortion, and an information ceiling for some classes. The pilot therefore tests whether
training-level interventions do anything **beyond** what a decision-level prior shift achieves for free.

| Choice | Justification |
|---|---|
| Model: MLP (all arms, 5 folds) | Equal to XGB in log loss (Δ ≤ 0.0013 at every window); 1–3 min per fold; the exp 9/10 training code path was reproduced bitwise |
| Model: XGB (weighting, folds 0–1) | Checks that the conclusion holds for trees; the stored exp 10 fold 0 was reproduced bitwise |
| Configurations H1 / H5 / H5+S+T | H1 = saturated model (an exact theoretical check of prior correction); H5 = history only; H5+S+T = the best development configuration |
| Unchanged baseline | The stored OOF predictions of the same cells |
| Hyperparameters | The baseline's fixed candidate in every arm. This isolates the intervention: no outer label chooses anything. Early stopping / round selection use the arm's own training objective on training-side data |

## 2. Candidate methods — principle, target problem and properties

| Method | Mathematical principle | Diagnosed problem it addresses | Families | Implementation change | Effect on probabilities | Effect on decisions | Calibration implication | Compute | Prior evidence (this repository) |
|---|---|---|---|---|---|---|---|---|---|
| Frequency-weighted CE, w_c = (N/(K n_c))^γ, normalised to mean 1 | population minimiser q ∝ w·p (prior shift) | H1 (if learning starved minorities) | MLR, XGB, MLP, LSTM | loss / sample weights | shifted toward rare classes; needs prior correction q/w | ≈ argmax w_c p_c | raw q miscalibrated on natural rows; corrected q close to, but not exactly, p | same as baseline | **Pilot:** see §3 |
| Effective-number class-balanced weights (Cui et al. 2019) | w_c ∝ (1−β)/(1−β^{n_c}) | as above | as above | as above | prior shift with softer weights; ≈ γ ≈ 0.47 here | as above | as above | same | not run: equivalent in kind to γ ≈ 0.5 (theory, `audit_math/loss_functions_and_objectives.md` §5) |
| Focal loss (Lin et al. 2017) | −(1 − p_y)^γ log p_y; **not proper** | hard examples | MLP, LSTM (XGB needs a custom objective) | loss | under-confident in a non-prior way; needs calibration | small | worse NLL | same | **Pilot:** focal2 |
| Training-only undersampling / oversampling | p_train(c \| x) ∝ ρ_c p(c \| x) | H1 | all | data sampler | prior shift by ρ, with less data (undersampling) | ≈ argmax ρ_c p_c | as for weighting | less / more | **Pilot:** us0.5 (majority undersampling); oversampling ≡ integer weights |
| Cost-sensitive decision rule argmax_c m_c p_c (m_c ∝ π_c^{−γ}) | Bayes decision under miss costs m | H6 (decision distortion) | **any** probabilistic model | none (post-hoc) | **unchanged** | shifted toward rare classes | unchanged (NLL, Brier, ECE identical) | negligible | Exp 2 (historical: "many false positives"); posthoc (this experiment) |
| Class thresholds / weights tuned for macro-F1 | argmax (log p + b), b fitted by coordinate ascent | H6, for the macro-F1 objective | any | none (post-hoc) | unchanged | as above | unchanged | small | posthoc |
| Temperature scaling | softmax(log p / T) | over- / under-confidence | any | post-hoc map | rescaled | almost none | improves NLL if miscalibrated | negligible | posthoc |
| Bias (prior) calibration | softmax(log p + b), fitted by NLL | marginal miscalibration | any | post-hoc map | per-class marginal shift | small | improves NLL if the marginals are biased | negligible | posthoc |
| Prior correction of a weighted model | p ∝ q / w | undoes the weighting | weighted models | post-hoc | restores natural-prior probabilities (exact only for a saturated model) | back to ≈ argmax | — | negligible | **Pilot** |
| Regularisation (weight decay, C, XGB λ) | complexity control | H5 | all | hyperparameter | — | — | — | per refit | stored tuning arms; **pilot** wd0, wd1e-3 |
| More training data (matches) | lower estimation error | H4/H5 (finite sample) | all | data (protocol-limited) | — | — | — | — | **Pilot:** learning curve frac0.25 / frac0.5 |
| Model-specific: NB de-duplication / interpolated back-off for chains | removes double counting; smooths sparse contexts | H7, count-model sparsity | NB/HNB, SMARKOV / ST-MARKOV | features / estimator | — | — | — | small | not run (proposed) |

## 3. Pilot results — MLP (5 folds, 690,147 rows)

ΔNLL in nats per row, with paired 95 % CIs. Baselines are the stored cells: MLP|H1 1.1594; MLP|H5 1.0522;
MLP|H5+S+T 0.9319.

### 3.1 Class weighting, undersampling, focal loss — H5+S+T

| Arm | Strict NLL | ΔNLL vs baseline | Macro-F1 | Balanced accuracy | Accuracy | Macro AP | Mean classwise ECE | Pass + Carry share |
|---|---|---|---|---|---|---|---|---|
| baseline (unweighted) | 0.9319 | — | 0.2232 | 0.2079 | 0.6822 | 0.2915 | 0.0009 | 0.912 |
| weighted γ = 0.5, raw q | 1.0953 | +0.163 [+0.161, +0.166] | 0.3003 | 0.3541 | 0.6262 | 0.2795 | 0.0270 | 0.698 |
| weighted γ = 0.5, prior-corrected | 0.9386 | **+0.0067** [+0.0061, +0.0073] | 0.2152 | 0.1982 | 0.6794 | 0.2877 | 0.0011 | 0.924 |
| weighted γ = 1.0, raw q | 1.6804 | +0.749 | 0.2351 | 0.4226 | 0.4142 | 0.2442 | 0.0595 | 0.387 |
| weighted γ = 1.0, prior-corrected | 0.9638 | **+0.032** [+0.031, +0.033] | 0.2052 | 0.1915 | 0.6721 | 0.2735 | 0.0015 | 0.941 |
| majority undersampling (ρ = min(1, w_c^{γ=0.5})), raw | 0.9561 | +0.024 | 0.2636 | 0.2519 | 0.6709 | 0.2908 | 0.0116 | 0.813 |
| undersampling, prior-corrected | 0.9328 | +0.0009 [+0.0004, +0.0014] | 0.2182 | 0.2036 | 0.6816 | 0.2916 | 0.0008 | 0.919 |
| focal loss γ = 2 | 0.9999 | +0.068 [+0.066, +0.070] | 0.2270 | 0.2092 | 0.6809 | 0.2848 | 0.0186 | 0.912 |

No arm improves macro AP over the baseline (0.2915). Weighting (γ = 0.5: 0.2795 raw / 0.2877 corrected; γ = 1: 0.2442 / 0.2735) and focal loss (0.2848) lower it. Undersampling leaves it unchanged (0.2908 raw / 0.2916 corrected). None improves the ranking of the classes. Raw re-weighted probabilities are miscalibrated on natural-distribution rows (classwise ECE 0.027–0.060); prior correction restores calibration (0.0008–0.0015). Focal loss is also miscalibrated (0.019). Per-class values: `pilot_per_class.csv`.

### 3.2 The decisive comparison: weighted training vs a free post-hoc rule

The post-hoc rule is argmax p_c / π_c^γ on the **unweighted** model. Its probabilities are unchanged.

| Configuration | Post-hoc rule vs argmax (macro-F1) | Weighted training vs post-hoc rule, same γ (macro-F1) | Accuracy difference, weighted − post-hoc |
|---|---|---|---|
| H1, γ = 0.5 | +0.0597 [+0.0586, +0.0607] | **−0.0000** [−0.0001, +0.0000] | −0.0004 |
| H5, γ = 0.5 | +0.0894 [+0.0874, +0.0914] | **+0.0002** [−0.0013, +0.0019] | +0.0001 |
| H5+S+T, γ = 0.5 | +0.0773 [+0.0750, +0.0796] | **−0.0002** [−0.0020, +0.0014] | −0.0040 |
| H5, γ = 1.0 | +0.0599 | **−0.0098** [−0.0116, −0.0081] | −0.0375 |
| H5+S+T, γ = 1.0 | +0.0159 | **−0.0040** [−0.0050, −0.0030] | +0.0006 |

**Weighted training reproduces the post-hoc decision rule at γ = 0.5, and does worse at γ = 1.** It also costs
log loss: +0.163 raw, and +0.0067 even after prior correction. The post-hoc rule keeps the original probabilities
and therefore the original NLL, Brier score and calibration.

### 3.3 Frequency-group trade-offs (H5+S+T; group means of per-class values)

Groups: frequent = Pass, Carry; intermediate = Pressure, Ball Recovery; infrequent = the other 11 classes.

| Arm | Recall: freq / interm / infreq | Precision: freq / interm / infreq | AP: freq / interm / infreq | Predicted share: freq / interm / infreq |
|---|---|---|---|---|
| baseline | .888 / .214 / .083 | .706 / .432 / .332 | .844 / .337 / .183 | .912 / .063 / .025 |
| weighted γ = 0.5 | .754 / .418 / .270 | .785 / .364 / .182 | .835 / .314 / .172 | .698 / .152 / .150 |
| weighted γ = 1.0 | .460 / .249 / .447 | .860 / .330 / .105 | .808 / .261 / .139 | .387 / .113 / .500 |
| undersampling | .831 / .389 / .122 | .740 / .381 / .296 | .843 / .334 / .183 | .813 / .145 / .041 |
| focal γ = 2 | .887 / .205 / .087 | .705 / .428 / .376 | .839 / .317 / .178 | .912 / .062 / .026 |

**Increased minority recall comes with:**
- lower minority **precision** (more false positives): .332 → .182 at γ = 0.5;
- lower frequent-class recall: .888 → .754;
- a **lower minority AP**: .183 → .172.

The weighted model ranks minority-class rows slightly *worse*. Its gain in recall comes from the shifted decision
threshold, not from better discrimination.

### 3.4 Regularisation and training size (H5+S+T unless stated)

| Arm | ΔNLL vs baseline [95 % CI] | Δ macro-F1 |
|---|---|---|
| weight decay 0 | +0.0001 [−0.0003, +0.0005] | +0.0001 |
| weight decay 1e-3 | +0.0002 [−0.0002, +0.0007] | −0.0011 |
| 50 % of fit matches | +0.0107 [+0.0101, +0.0114] | −0.0063 |
| 25 % of fit matches | +0.0249 [+0.0240, +0.0260] | −0.0131 |
| H5: 50 % / 25 % of fit matches | +0.0026 / +0.0065 | +0.001 / +0.001 |

Weight decay in {0, 1e-4, 1e-3} had no measurable effect; other regularisers were not tested. Data size matters,
especially for the spatio-temporal configuration (errata X5).

### 3.5 Post-hoc decision rules and calibration on the stored models

Fitted on the other four folds (`../behaviour/posthoc_metrics.csv`, `posthoc_bootstrap.csv`):

| XGB\|H5+S+T | Strict NLL | Macro-F1 | Balanced accuracy | Accuracy | Pass + Carry share |
|---|---|---|---|---|---|
| argmax | 0.9306 | 0.2361 | 0.2158 | 0.6835 | 0.911 |
| prior_power 0.25 | 0.9306 | 0.2942 | 0.2878 | 0.6743 | 0.825 |
| prior_power 0.5 | 0.9306 | 0.3099 | 0.3551 | 0.6357 | 0.708 |
| prior_power 1.0 (balanced rule) | 0.9306 | 0.2460 | **0.4289** | 0.4274 | 0.390 |
| macro-F1 weights | 0.9306 | **0.3187** | 0.3320 | 0.6376 | 0.716 |
| temperature scaling | 0.9305 | 0.2361 | 0.2158 | 0.6835 | 0.911 |
| bias calibration | 0.9307 | 0.2367 | 0.2164 | 0.6834 | 0.911 |
| "rebalanced" probabilities p/π^0.5 (what ideal weighting yields) | **1.0850** | 0.3099 | 0.3551 | 0.6357 | 0.708 |

**Calibration methods change almost nothing.** The models are already calibrated: ΔNLL ≤ 0.0001 for XGB, MLP,
MLR and MARKOV. The exception is NB|H5, where temperature scaling improves NLL from 1.281 to 1.246.

**Decision rules expose a clear frontier.**
- **macro-F1:** maximised around γ ≈ 0.5 or with fitted weights.
- **balanced accuracy:** maximised at γ = 1.
- **accuracy:** maximised by argmax.

No single rule is best for all metrics. This is expected from decision theory (`audit_math/loss_functions_and_objectives.md` §4).

## 4. Pilot results — XGB (folds 0–1 only; registered as a check)

Same procedure as experiment 8/10 (θ_A; rounds by the pooled inner curve, here on the arm's weighted inner NLL;
refit on the outer-training rows). Weights were computed separately for each training partition. The baseline
fold 0 was reproduced **bitwise**. Evaluation covers the 275,248 rows of folds 0–1 only.

| Arm | Rounds (fold 0 / 1) | Strict NLL | ΔNLL vs baseline [95 % CI] | Macro-F1 | Balanced accuracy | Accuracy | Macro AP | Mean classwise ECE | Pass + Carry share |
|---|---|---|---|---|---|---|---|---|---|
| baseline (stored exp 10) | 174 / 178 | 0.9288 | — | 0.2373 | 0.2163 | 0.6846 | 0.2991 | 0.0012 | 0.911 |
| weighted γ = 0.5, raw | 107 / 107 | 1.0768 | +0.148 [+0.144, +0.152] | 0.3102 | 0.3495 | 0.6392 | 0.2902 | 0.0259 | 0.718 |
| weighted γ = 0.5, prior-corrected | — | 0.9349 | **+0.0061** [+0.0055, +0.0067] | 0.2258 | 0.2058 | 0.6828 | 0.2969 | 0.0015 | 0.917 |
| weighted γ = 1.0, raw | 53 / 53 | 1.6370 | +0.708 | 0.2515 | 0.4248 | 0.4359 | 0.2625 | 0.0591 | 0.400 |
| weighted γ = 1.0, prior-corrected | — | 0.9508 | **+0.022** [+0.021, +0.023] | 0.2111 | 0.1921 | 0.6777 | 0.2901 | 0.0023 | 0.925 |
| post-hoc prior_power(0.5) on the baseline | — | 0.9288 (unchanged) | 0 | 0.3126 | 0.3575 | 0.6372 | 0.2991 (unchanged) | 0.0012 (unchanged) | 0.709 |
| post-hoc prior_power(1.0) on the baseline | — | 0.9288 (unchanged) | 0 | 0.2477 | 0.4310 | 0.4288 | 0.2991 (unchanged) | 0.0012 (unchanged) | 0.391 |

**Weighted training vs the post-hoc rule (decisions, paired).**

| γ | Macro-F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| 0.5 | −0.0024 [−0.0045, −0.0003] | −0.0080 | +0.0020 [+0.0011, +0.0028] |
| 1.0 | +0.0038 [+0.0024, +0.0052] | −0.0062 | +0.0071 [+0.0056, +0.0088] |

**Interpretation.** XGB agrees with the MLP on the essentials:
1. The decision effect of weighting is reproduced, to within ±0.004 macro-F1, by the free post-hoc rule. The
   small residual differences have **opposite signs** in different arms and models (MLP γ = 1: −0.004; XGB
   γ = 1: +0.004), so there is no consistent advantage.
2. The probabilities are worse even after exact prior correction (+0.006 / +0.022 nats), and the ranking quality
   falls (macro AP 0.2991 → 0.2969 / 0.2901).
3. Weighting also changed the selected number of rounds (≈ 175 → 107 → 53). The weighted objective converges to a
   *less* resolved model under the same θ_A. This is one plausible mechanism of the discrimination loss, but it
   is not isolated.

Limitation: 2 folds, 1 seed, θ_A only.

## 5. Interim conclusion of the pilot (exploratory)

1. **Training-level re-weighting or resampling is not justified as the primary method.**
   - At γ = 0.5 its macro-F1 matches a free post-hoc decision rule (MLP); at γ = 1 it is worse for MLP and +0.004
     better for XGB (2 folds).
   - It always costs log loss, and its minority-class AP is lower.
2. **The imbalance treatment belongs in the decision layer.** Probabilities are kept as the primary output (log
   loss, Brier, calibration); a cost-sensitive or metric-targeted decision rule is reported *separately*, with
   its precision / recall trade-offs per class. The choice of rule is a **decision-theoretic choice of the
   objective** (accuracy, balanced accuracy or macro-F1), not a modelling fix.
3. **Among the tested changes, only added information improved minority-class discrimination.**
   - S-GEO lifted Shot AP ×5.5; more data helps the rich configurations.
   - Targeted features for the Pass/Carry/Pressure ambiguity are the most promising direction for discrimination.
