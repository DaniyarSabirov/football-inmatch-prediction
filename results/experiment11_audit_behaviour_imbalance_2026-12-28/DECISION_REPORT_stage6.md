# Experiment 11 — Stage 6 decision report (mandatory approval checkpoint)

**Date:** 2026-12-28. **Task:** `actions15_360current_v1` (unchanged).

**Status.**
- Stages 1–5 are complete: independent audits, behaviour diagnosis, root-cause assessment, candidate methods,
  and an exploratory pilot.
- **The final test was never loaded.** (Nothing had been committed when this report was written.)
- No expensive full-scale experiment has been launched.
- **This report asks for approval of the next step.**

All numbers are out-of-fold development estimates. Pilot results are exploratory: they guide the choice of
direction and do not confirm a method. Details and evidence are in the linked reports (paths relative to this
directory).

---

## 1. Verified mathematical findings (`audit_math/math_audit_report.md`)

- **Reconstruction from code.** All 17 model variants and all evaluators were reconstructed from code alone, then
  compared with the documentation.
- **No mathematical error changes a reported benchmark number.**
- **Training objective vs evaluation metric.**
  - CE is the training objective only for MLR (penalised sum), XGB (regularised sum, stage-wise), MLP and LSTM
    (mean CE with **decoupled** AdamW weight decay — not an L2 term).
  - MARKOV (Lidstone hard back-off), NB/HNB (joint likelihood), HMM (EM, MAP) and RF (Gini) are *estimated*
    differently. For them, log loss is only an evaluation metric and a selection criterion.
- **One implementation error.** `src/unified_benchmark/evaluation.py:177-189` maps a −∞ CI endpoint to +∞. It
  affects 5 rows and 1 significance flag of a historical RF diagnostic. Not modified (historical code rule).
- **31 documentation inconsistencies.**
  - "MLR\|H1 and MARKOV\|H1 coincide": only in the limit.
  - XGB "mean" loss and log-prior intercept: wrong.
  - Undocumented HMM training on non-360 events.
  - T-MARKOV "+T" label: one binned variable, not T_w.
  - p-value conventions.
  - "order-(w−1)" wording.
- **Reference tests.** 14 new reference tests pass. They cover:
  - the weighted-CE prior-shift identity and the exactness of prior correction;
  - torch and sklearn weight normalisation;
  - NB ≡ sklearn;
  - the Markov back-off rule;
  - AP with ties.

## 2. Exact dataset and fold statistics (`audit_data/dataset_cv_audit_report.md`)

- **Rebuild from raw data.** The canonical rows were re-derived from the raw StatsBomb files by an independent
  implementation:
  - **304 matches, 782,377 observations, 690,147 rows** (52,956 targets without 360);
  - every target, current class, history lag and boundary is identical to the manifest.
- **Folds.** 244/243 training and 60/61 validation matches per fold; 137,423–139,052 validation rows; zero match
  overlap.
- **Fold reproducibility.** The fold assignment reproduces exactly (5/5) from its rule, applied to the
  experiment-2 *filtered8* rows.
- **OOF predictions.** All **410** stored OOF cells:
  - cover every row exactly once;
  - match their hashes;
  - reproduce every reported strict NLL to 1e-6.
- **Isolation.**
  - Temporal features were recomputed from raw timestamps, with no future leakage.
  - Final-test isolation is verified from metadata.
- **Hyperparameters.** Exp 8–10 used one **a-priori fixed candidate** per family. Only XGB rounds and the neural
  early-stopping epoch are data-selected. This should be stated precisely in the thesis.

## 3. Actual vs predicted class distributions (`behaviour/behaviour_report.md` §1)

- **Mean probability vs actual frequency.** The mean predicted probability matches the actual frequency for
  Pass/Carry/Pressure (ratio 0.989–1.001), and approximately for the rare classes (XGB/MLR within ±1.4 %;
  MLP/LSTM up to ±7 %).
- **Argmax labels are distorted.**
  - The argmax labels are 91–100 % Pass + Carry, against 73.2 % actual.
  - Classes never predicted: 13 at H1, 6 at XGB\|H5, 0–1 at H5+S(+T).
- **The distortion is in the decision rule, not in the probabilities.** NB is the exception: its probabilities are
  biased.

## 4. Main confusion patterns (§3)

Three confusions are **50 % of all errors** (XGB\|H5+S+T): actual Pressure predicted as Pass (21 %), Pass as Carry
(17 %), Pressure as Carry (11 %). This is the "team's own next action vs opponent's pressure" ambiguity.

- Dribble and Dispossessed are predicted as Pass about 90 % of the time; Interception as Carry about 89 %.
- When a minority class *is* predicted, precision is 29–56 %.
- Foul Committed (25 predictions) and 50/50 (1) are practically never predicted. 50/50 is ranked
  above chance (AUC 0.95) but has AP 0.015 (errata X6).

## 5. Evidence on Pass and Carry dominance (§1, §5)

**Genuine transition structure.** Under the *true* empirical P(next | current), the mode is Pass or Carry for
**all 15** current classes. An oracle H1 argmax predicts only these two classes, which is exactly what every model
does at H1.

**Interpretation.** Pass/Carry dominance is (a) genuine structure, plus (b) the argmax rule, plus (c) limited
discriminative information for several classes. No evidence of a learning failure caused by imbalance was found in the
tested settings (errata X4).

## 6. Evidence on current-event dependency (`hypotheses/information_and_overfitting_report.md` §3)

- **e_t is the dominant variable.** It is worth 0.438 nats, 66 % of the best model's total gain.
- **Removing e_t is costly.** It costs 0.376 nats (H5), and 0.185 nats with S+T present.
- **S+T are partial proxies of e_t.** Networks recover 71 % of e_t's entropy from lags+S+T, so "without the
  current event" configurations are not current-event-free.
- **Flexible models use context legitimately.** They gain ≥ 0.2 nats beyond H1: after Pressure through history,
  after Duel and Dribble through space.
- **Count models use context poorly.** Their limitation is sparsity.

## 7. Evidence on H1 vs additional information (same report §2; 140 matched comparisons)

**The supervisor's concern is correct for:**
- **NB** (H1 → H5: +0.123 nats, every match worse);
- **HNB with S-GEO** (+0.6 to +2.9);
- **the HMM zone emission** (+0.11 to +0.17);
- **the discretised chains at H5 vs H2** (SMARKOV +0.022, T-MARKOV +0.005, ST-MARKOV +0.025);
- **SMARKOV → ST-MARKOV at H1** (+0.0012);
- negligibly, **MLP/LSTM H1+S → H1+S+T** (+0.001, within seed variation).

**It is not correct for MARKOV, MLR, XGB, MLP, LSTM and RF-mix.** Every history or spatial addition improves NLL
(CI excludes 0; usually all 304 matches improve). RF × T was not available at this stage; phase 2 (F2) later found RF-mix
worse at H1+T and H1+S+T (errata X10).

**Likely source of the confusion.** The earlier "Unified comparison I" table bolded the best value *per column*.
In the H1 column, seven families tie at 1.1585, so for MARKOV and MLR the only bold cell in their row is H1. Read
row-wise, this wrongly suggests "H1 is best". The revised tables use no bold and separate row-wise from
column-wise markers.

## 8. Root-cause hypotheses (`hypotheses/root_cause_assessment.md`)

| Hypothesis | Verdict | Confidence |
|---|---|---|
| H2 transition structure | supported (main at H1) | high |
| H6 decision rule | supported (mechanism of the frequency distortion) | high |
| H4 insufficient information | supported for Dribble, Miscontrol, Dispossessed, Interception, Foul, 50/50; partly Pressure | moderate–high |
| H1 imbalance as a learning failure | **not supported** (calibrated per class; weighting ≈ prior shift in MLP and XGB; corrected weighted probabilities worse in both) | high (MLP, 5 folds), moderate (XGB, 2 folds) |
| H3 excessive e_t dependency | partly (legitimate reliance; count models sparsity-limited) | moderate |
| H5 overfitting | no evidence of harmful overfitting for MLR / XGB / MLP / LSTM (errata X5); sparsity for the discretised chains | moderate–high |
| H7 model assumptions (NB, HMM) | supported | high (symptom) |
| H8 implementation / evaluation error | not supported for any benchmark number | high |

## 9. Missing model results (`coverage/missing_results_investigation.md`, `coverage/coverage_matrix.md`)

Every empty cell now has an evidence-based status.

| Missing cells | Status |
|---|---|
| MARKOV × S/T | analogues SMARKOV [S-DISC-ZP] and T-MARKOV [T-DISC] existed but were printed elsewhere (omitted) |
| MARKOV × S+T | **recovered**: ST-MARKOV, 5 folds |
| HMM / NB / HNB × T | implementation does not exist; low scientific value (H7) |
| RF × {T, S+T} | implementation exists, never run; cheap; proposed |
| LSTM × S-only, FREQ × inputs | inapplicable by definition |
| "-T" in HNB names | temperature, not temporal |

Revised Tables A–D: `tables/revised_tables.md` (+ CSVs).

## 10. Candidate imbalance treatments (`pilot/pilot_report.md` §2)

Twelve candidates were analysed for principle, target problem, effects on probabilities, decisions and
calibration, cost, and prior evidence:
- frequency / effective-number weighting;
- focal loss;
- under- / oversampling;
- cost-sensitive decision rules;
- metric-targeted thresholds;
- temperature and bias calibration;
- prior correction;
- regularisation;
- more data;
- NB de-duplication;
- interpolated back-off.

## 11. Pilot configurations and results (`pilot/pilot_report.md` §3–4)

**Design.**
- MLP: 5 folds, 125 fold runs.
- XGB: folds 0–1.
- Baseline = the stored cells, reproduced **bitwise** by the pilot code (gates).

**Results.**
- **Weighted CE (γ = 0.5), H5+S+T.**
  - Raw: macro-F1 +0.077, balanced accuracy +0.146, accuracy −0.056, NLL +0.163.
  - Prior-corrected: NLL **+0.0067** [+0.0061, +0.0073], i.e. worse than unweighted.
  - Macro-F1 is **not distinguishable from the free post-hoc rule** argmax p/π^0.5 (Δ macro-F1 −0.0002 [−0.0020, +0.0014]).
- **γ = 1:** worse than the post-hoc rule (Δ macro-F1 −0.004 / −0.010).
- **Undersampling:** a prior shift with no discrimination gain.
- **Focal loss:** NLL +0.068 for macro-F1 +0.004.
- **Weight decay** 0 / 1e-3: no effect.
- **Training-data size:** halving costs +0.011 nats (H5+S+T); consistent with a data-limited richer configuration.
- **Post-hoc rules on XGB\|H5+S+T** (probabilities unchanged, NLL 0.9306):
  - macro-F1 0.236 → 0.310 (γ = 0.5) or 0.319 (fitted weights);
  - balanced accuracy 0.216 → 0.429 (γ = 1);
  - accuracy 0.684 → 0.636 / 0.427.
- **XGB weighted pilot** (folds 0–1, bitwise-reproduced baseline):
  - weighted γ = 0.5 vs the post-hoc rule: macro-F1 −0.0024 [−0.0045, −0.0003];
  - γ = 1: +0.0038 [+0.0024, +0.0052], with balanced accuracy −0.006;
  - prior-corrected NLL +0.0061 / +0.022;
  - macro AP 0.299 → 0.297 / 0.290.

  This confirms "no consistent gain beyond a prior shift; a loss in probability quality".

## 12. Advantages and disadvantages

| Approach | Advantages | Disadvantages |
|---|---|---|
| Post-hoc cost-sensitive / metric-targeted decision rule | free; keeps probabilities and their calibration, NLL and Brier; any model; transparent decision-theoretic meaning | requires choosing the objective (accuracy vs balanced accuracy vs macro-F1); more false positives; lower accuracy |
| Weighted CE / resampling | standard in the literature | no gain over the post-hoc rule; costs NLL and AP; distorts probabilities (needs correction); re-tuning needed |
| Focal loss | — | improper scoring rule; worse NLL; negligible F1 gain |
| Calibration (T / bias) | cheap | the discriminative models are already calibrated; helps NB only |
| Regularisation | — | no measurable effect in the tested range |
| More / better information (features, matches) | the only lever that improved minority discrimination (S-GEO: Shot AP ×5.5) | requires feature cards and leakage tests; more data is protocol-limited |

## 13. Calibration and probabilistic-prediction implications

- The primary benchmark (strict NLL, Brier, ECE) should stay on the **unweighted, natural-distribution
  probabilities**. Those are calibrated.
- Any imbalance treatment should be a **separately reported decision layer**. Its decision scores are not
  probabilities and must never be scored with NLL.
- Raw re-weighted probabilities are miscalibrated on natural rows (classwise ECE 0.027–0.060). Prior correction
  restores calibration but not discrimination.

## 14. Recommendations

**Primary recommendation (A).** Keep the benchmark probabilistic and unweighted. Add a **decision-layer
analysis** for all 15 classes, reported separately with per-class precision/recall trade-offs and the frequency
groups. Report three decision rules, each tied to an explicit objective:
1. argmax (accuracy);
2. prior-power γ selected by nested inner CV for macro-F1;
3. the balanced rule γ = 1 (balanced accuracy).

**Secondary (B).** Improve minority-class *discrimination* through information:
- (B1) a feature card and leakage test for causal possession or attacking-direction context, targeting the
  Pass/Carry vs Pressure ambiguity;
- (B2) per-class learning curves.

**Model-specific completion (C).**
- (C1) RF × {+T, +S+T}, completing Tables C/D;
- (C2) an interpolated back-off for SMARKOV/ST-MARKOV (sparsity remedy);
- (C3) an NB / HNB de-duplication ablation (tests H7 causally).

**Alternative.** If the supervisor wants a *training-level* imbalance method in the thesis regardless, the
evidence supports at most **one** confirmatory comparison:
- weighted CE (γ = 0.5) + prior correction vs post-hoc prior-power;
- with nested inner-CV selection of γ;
- labelled as a negative/neutral result.

Broad weighting grids are **not** recommended.

**Documentation.** Errata file `docs/errata_2026-12-28.md` (A2, A4, A5, A7, A10, A11, A13), plus precise
"fixed a-priori candidate" wording for Exp 8–10. Historical reports stay unchanged.

## 15. Proposed full experimental plan (requires approval)

| Step | Content | Families / configurations | Protocol | Estimated compute (from logs) |
|---|---|---|---|---|
| F1 | Decision-layer study: γ (prior power) and class-weight vectors for macro-F1 selected by **nested inner CV** on inner OOF predictions | MARKOV, MLR, XGB, MLP, LSTM × H1, H5, H5+S, H5+S+T | inner OOF predictions are needed. MLP: 4 inner refits × 5 folds ≈ 6–8 min per configuration; XGB: inner boosters already in the lock-step curve, refit and save (≈ 15 min per fold); count models: seconds; LSTM: ≈ 40 min per fold | MLP ≈ 0.5 h, XGB ≈ 5 h, LSTM ≈ 13 h (optional), count + MLR (C = 10, H5+S+T ≈ 25 min per fold) ≈ 8 h |
| F2 | RF-orig / RF-mix × {H1, H2, H5} × {+T, +S+T} | RF | exp 9 fixed candidate and OOB λ, as in exp 9 | ≈ 3–5 h |
| F3 | Interpolated (hierarchical-Dirichlet) back-off for SMARKOV / T-MARKOV / ST-MARKOV | count chains | new task-independent estimator; nested inner CV for β, n_min | < 1 h |
| F4 | NB / HNB de-duplication ablation (S-GEO without exact duplicates; with a correlation-aware variant) | HNB-hist(-T) × H5+S | exp 9 protocol | ≈ 1 h |
| F5 | Multi-seed check of the decision-layer conclusion | MLP H5+S+T, seeds 1–2 | as F1 | ≈ 0.5 h |
| F6 (optional, needs a separate approval of feature cards) | Causal possession / direction context for the Pass/Carry/Pressure ambiguity | MLP, XGB × H5+S+T(+new) | feature card + truncation test first | ≈ 2–4 h after approval |
| F7 (optional) | One confirmatory weighted-CE comparison (γ by nested CV, prior-corrected) | MLP H5+S+T | as pilot | ≈ 1 h |
| F8 | Stage 8 independent re-audit of all new results | — | separate verification code | ≈ 2 h analyst time |

**Total for the recommended core (F1 without LSTM, F2–F5, F8):** about 15–20 h of computation on this machine,
plus the optional items.

## 16. Estimated computational requirements

Measured in this session: MLP 1.5–2.5 min per fold (1 thread); XGB H5+S+T 13 min per fold (6 threads, inner curve
plus refit); MLR H5+S+T 22–43 min per fold; RF H5+S-GEO 10 min per fold; count models < 1 min per fold.

- **Machine:** 8 cores, of which two are permanently occupied by foreign WebKit processes; 8 GB RAM.
- **Disk:** 8.7 GiB free at 20:16 (14 GiB at session start); F1 with inner OOF storage for XGB and MLP needs about 2–4 GB, so the disk must be checked before launch.
- **Output size:** each additional OOF cell needs about 85 MB.

## 17. Remaining uncertainties

1. **Pilot breadth.** The pilot uses one seed and the fixed candidate. XGB weighting was tested on 2 folds only.
2. **No confirmatory selection yet.** The post-hoc rules' parameters were cross-fitted on outer OOF predictions of
   other folds. That is development-side, but it is not the nested inner protocol a confirmatory claim needs
   (F1).
3. **Causes not isolated.** The NB and HMM mechanisms are supported but not isolated (F4).
4. **Pressure ambiguity.** Whether more information can resolve it is unknown (F6).
5. **HMM status.** The HMM training population was undocumented, and its fits are unconverged. It is an
   exploratory family, and no conclusion depends on it.
6. **Shared-information effects.** The temporal gains are consistent with StatsBomb annotation conventions (e.g.
   zero gaps for Carry), not necessarily with physical dynamics.

---

**Approval requested.** Which of F1–F8 should be executed? And should the errata file be written?
