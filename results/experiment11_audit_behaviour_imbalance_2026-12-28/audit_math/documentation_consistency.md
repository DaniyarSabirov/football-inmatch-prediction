# Documentation versus code: consistency audit of the mathematical descriptions

Audit date: 2026-12-28. Task: `actions15_360current_v1` (K = 15). Read-only audit: no existing file was modified,
and no final-test data, raw data or training data was loaded.

## 0. Method

**Reference for "what the code does".** The three code-only reconstructions in this directory:
- `reconstruction_count_models.md` (cited as **RC §n**);
- `reconstruction_discriminative_models.md` (**RD §n**);
- `reconstruction_evaluation.md` (**RE §n / Fn**).

Where a reconstruction left a point open, I read the code directly (file:line given).

**Additional checks made for this report** (read-only):
- `src/sequence_models/categorical_hmm.py:222-247`: the EM stopping rule is `|Δobjective|/n_obs < tol`.
- The stored HMM checkpoint `meta.json` files (`data/interim/unified_spatial_experiment9/checkpoints/primary/HMM/*/fold*/meta.json`):
  - all 15 event-only fold tasks have `converged = False` and `n_iter = 200`;
  - all 15 zone fold tasks have `converged = True` and `n_iter = 66–86`;
  - `n_observations` is 624,868–626,676.
- `src/spatial_experiment8/evaluation.py:112` and `scripts/unified_spatial_experiment9/evaluate.py:113`: the
  bootstrap p-value is `2·min(mean(d≤0), mean(d≥0))`, with no +1 correction.
- `src/unified_benchmark/evaluation.py:176-189` and `tests/test_unified_benchmark_evaluation.py:229-234`: the
  percentile helper and its test. The test covers only +∞ replicates.
- `results/unified_benchmark_audit_2026-12-07/tables/prediction_identity_checks.csv` and
  `all_configurations_metrics.csv`, for the MLR|H1 versus MARKOV|H1 identity.
- `results/unified_benchmark_audit_2026-12-07/tables/selection/MLR_*.csv`, for the selected C.
- `reports/comprehensive_results_2026_12_16/master_results_all_models_all_variants.csv`, for HNB-hist|H_w
  against NB|H_w and for the HNB-gauss-T zeros.
- `scripts/spatial_experiment8/run_training.py:177`, `scripts/unified_spatial_experiment9/run_worker.py:373` and
  `scripts/temporal_experiment10/run_worker.py:210`: which MLR polish is used in each experiment.

**Documents read in full.** The `docs/thesis/` chapters 02, 03, 05, 07, 08, 09 and 10; the notation standard; the
terminology registry; `docs/errata_2026-12-15.md`; `mathematical_formula_reference.md` (v1.1); the five unified
benchmark files; experiment 9's `experimental_protocol.md` and `limitations.md`; the model, metric, results,
limitations and audit sections of the comprehensive report v1.1 `.tex`; and the task, features, models,
statistics, T-MARKOV, calibration and limitations sections of the experiment 10 report v1.2 `.tex`. The
experiment 10 v1.0 and v1.1 `.tex` files were only grepped. Two passages outside the list were read because
they bear on items 8 and 5: experiment 9's `report/experiment9_report.tex` (lines 110–121) and its config
(lines 85–98).

**Classification labels.**
- **DOC**: documentation inconsistency. The text disagrees with the code, with another document, or with the
  notation standard. The code is correct as designed.
- **IMPL**: implementation inconsistency. The code disagrees with its own registered configuration or with
  the protocol, or has a defect.
- **MATH**: mathematical error. A formula or mathematical claim in the text is wrong as stated.
- **OK**: correct, no issue.
- **UNRES**: unresolved. The question cannot be closed from the code and the documents, for example because
  it needs an approval decision or run artefacts that were not inspected.

**Severity.** H = affects the interpretation of a reported result or a protocol rule. M = a wrong formula or
statement that does not change any number. L = wording or omission.

**Historical documents.** Chapters 02 and 03 (experiment 4, scenarioD15, Protocol A) and the experiment 5–9 and
unified-benchmark documents are historical. Under the project policy they are not edited. Their
inconsistencies are listed so that they can be recorded in a future errata file, and they are marked
*(hist.)*.

---

## 1. Summary table of inconsistencies

| # | Document : line | What it says | What the code does | Class | Sev. |
|---|---|---|---|---|---|
| D1 | `reports/comprehensive_results_2026_12_16/mathematical_formula_reference.md` §1.5 l.108–116; comprehensive `.tex` v1.1 l.209–220 | Bootstrap p-value for "Exp 8–10" is `2·min{(1+#≤0)/(n+1), (1+#≥0)/(n+1)}`, with minimum 2/1001 | Only Exp 10 uses the +1 form (`evaluate_pilot.py:61-63`). Exp 8 (`src/spatial_experiment8/evaluation.py:112`) and Exp 9 (`scripts/unified_spatial_experiment9/evaluate.py:113`) use `2·min(mean(d≤0), mean(d≥0))`, which can be 0 (RE §6, F4) | DOC | M |
| D2 | `results/unified_spatial_benchmark_experiment9_2026-12-09/limitations.md` l.30–31 | "p = 0 means … no replicate had the opposite sign. The attainable minimum is about 0.001" | p = 0 is attainable, and the smallest positive value is 2/1000 = 0.002 (code as in D1). This also contradicts D1's "minimum 2/1001" for Exp 9 | DOC *(hist.)* | L |
| D3 | `results/unified_benchmark_audit_2026-12-07/evaluation_metrics.md` l.57–60; `mathematical_verification.md` V9 l.103–110; `log_loss_and_likelihood.md` l.72 | "percentile endpoints touching +∞ replicates are +∞"; the infinite-replicate handling is "Checked" | `percentile_interval` returns **+∞ for any non-finite order statistic, including −∞** (`evaluation.py:185-186`). This gives inverted CIs such as (+∞, −0.01883) in `statistical_comparison.csv` (RE F1). The test checks only +∞ (`test_unified_benchmark_evaluation.py:229-234`). **No document acknowledges the bug** | IMPL (undocumented) | M |
| D4 | `results/unified_benchmark_audit_2026-12-07/model_definitions.md` l.85–86 | XGB "Each round minimises a second-order expansion of the **mean** cross-entropy plus γT + ½λΣleaf²" | The loss is a **sum** Σ_i w_i·CE_i. λ and `min_child_weight` are absolute, in Hessian units (RD §3.3). The sibling file `training_objectives.md` l.15 correctly gives a sum | DOC/MATH *(hist.)* | M |
| D5 | `results/unified_benchmark_audit_2026-12-07/model_definitions.md` l.23 | "Order `w−1` chain with longest-sufficient-context back-off" | A back-off chain of maximum order w (RC §2; notation standard rule 1). This line is **not listed in `docs/errata_2026-12-15.md`**, although row A lists three other files in the same directory | DOC *(hist.)* | L |
| D6 | Code docstrings `src/unified_spatial_experiment9/registry.py:143` and `src/unified_benchmark/fast_models.py:9` | "order-(w−1) back-off Markov chain" | Same as D5 (RC I6). Not in the errata | DOC | L |
| D7 | `mathematical_formula_reference.md` l.206; comprehensive `.tex` l.358–359 | "Tuned protocol (Experiment 6A and the unified benchmark): Newton–Cholesky, with C nested over {10⁻⁴,…,10⁴}" | Unified: a 9-value grid {1e-4…1e4} (RD §1). **6A: the grid {0.01, 0.1, 1, 10, 100} with a pre-declared edge extension** (`logistic_h5_experiment.py:249-270`; `docs/thesis/07_logistic_regression_h5.md` l.148) | DOC | L |
| D8 | `mathematical_formula_reference.md` l.204 ("float32 L-BFGS-B, then float64 L-BFGS-B"); comprehensive `.tex` l.354 | The same two-phase L-BFGS-B solver for Exp 8/9/10 | Exp 9 ran the float64 phase as the **exact damped-Newton polish** (`run_worker.py:373`, `models.py:268-269`; experiment 9's protocol l.39 says "LBFGS + Newton polish"). Exp 8 primary and Exp 10 used float64 L-BFGS-B (`run_training.py:177`; `temporal_experiment10/run_worker.py:210`) | DOC | L |
| D9 | `mathematical_formula_reference.md` l.209; comprehensive `.tex` l.367 | XGB score z_{t,c} = Σ_r f_{r,c}(x_t), with no intercept | z_c = base_c + Σ f. `base_score` is the **class-frequency vector, used directly as margins** (xgboost 3.1.3; RD §3.2). `model_definitions.md` l.85 has base_k, so the two documents disagree | DOC | L |
| D10 | `docs/thesis/05_xgboost_gradient_boosting.md` l.156–157 (and l.83, l.196–197) | XGB-F0 shrinks "toward intercept b (the marginal)"; "the log-loss-based intercept" | The base margin is the raw frequency vector π, not log π. So softmax(b) ≠ the marginal, and the intercept is not obtained by minimising log loss (RD §3.2, toy check). The boosting rounds absorb the offset, so no number changes | MATH *(hist.)* | L |
| D11 | `docs/thesis/05_xgboost_gradient_boosting.md` l.130 | `min_child_weight` = "the minimum hessian sum H per leaf (a sample-size floor)" | It is the Hessian sum Σ 2p(1−p)w, which is correct, but **not a sample-size floor**: each row contributes at most 0.5 per class (RD §3.3). The text correctly states the factor 2 at l.112–119 | DOC *(hist.)* | L |
| D12 | `mathematical_formula_reference.md` l.222; comprehensive `.tex` l.382 | "RF — Gini impurity, n_tree = 200, minimum leaf size 20, √d features per split" (stated for the whole family) | True only for experiment 9 (fixed candidate C). Exp 7 and unified RF\|H select from 8 candidates by strict inner CV. The selections were C or **D (depth 16, leaf 5)** (RD §2.3–2.4; `docs/thesis/10_random_forest_h5.md` §18) | DOC | L |
| D13 | Comprehensive `.tex` l.474–475 | "Conditioning on the current event (w = 1) reduces this to 1.1585 for every well-specified family: MARKOV, NB and MLR **coincide** at w = 1" | They agree only approximately. MLR\|H1 − MARKOV\|H1: Δ𝓛 = 2.45e-6 nats, max\|Δp\| = 2.6e-3. NB\|H1 − MARKOV\|H1: Δ𝓛 = 4.6e-9, max\|Δp\| = 2.8e-4 (`prediction_identity_checks.csv`). The two models are equivalent only as C → ∞ and α → 0 (RD §1.6) | DOC (over-statement) | L |
| D14 | `docs/thesis/03_thesis_draft_methodology.md` l.180 *(hist., Exp 4)* | "These results confirm empirically the theoretical equivalence of the two models under identical information" | The theoretical identity holds only for the unpenalised MLR against the α = 0 chain (02 Claim 1). The compared fits were finite C against α = 1, with different shrinkage targets (RD §1.6). The text reports the measured difference, so the word "equivalence" overstates it | DOC *(hist.)* | L |
| D15 | `results/unified_spatial_benchmark_experiment9_2026-12-09/limitations.md` l.8–11 | "In 15 of the 30 HMM fits, Baum–Welch stopped at the 200-iteration cap without meeting the **absolute** tolerance 1e-6 … the **relative change was about 1e-12**" | The criterion is the **per-observation** change \|Δobjective\|/n_obs < 1e-6 (`categorical_hmm.py:228,245`). A fit that does not converge therefore still changes by ≥ 1e-6 per observation (≥ 0.63 nats, i.e. a relative change ≥ ~8.6e-7 at \|LL\| ≈ 7.25e5). A relative change of 1e-12 would have met the criterion, so the sentence contradicts the code. Also, the "30 fits" are 30 fold tasks but only **10 distinct EM fits**: the event-only HMM is identical for w ∈ {1,2,5}, with the same n_iter and n_obs (RC §7) | DOC *(hist.)* | M |
| D16 | Experiment 9 `experimental_protocol.md` l.48; `mathematical_formula_reference.md` l.174–189; comprehensive `.tex` l.326–343, l.674–697 | The HMM is described without its training population, its objective or its convergence status | EM is trained on **all canonical events of the outer-training matches, including events without a usable 360 snapshot** (626,421 observations against 552,724 eligible rows in fold 0; RC §7, U1). The objective is a **MAP estimate under Dirichlet(2)** (pseudo-count 1), not the ML estimate. **All 15 event-only fold tasks stopped unconverged at 200 iterations.** Only `report/experiment9_report.tex` l.117 mentions the population ("on all canonical events of the training matches"), and none of these documents flags it as an exception to "no extra training rows for non-spatial models" | UNRES (protocol approval) + DOC (omission) | M |
| D17 | Comprehensive `.tex` l.197 ("Three binning conventions occur in the stored results") and `mathematical_formula_reference.md` §1.4 | Three ECE conventions | Three **equal-width** conventions (E10, E15-floor, E15-right) are correctly described. Exp 10 also stores an **equal-mass** ECE (`ece_top_adaptive`, `evaluate_10c.py:128-131`; Exp 10 report Table "ECE_ad") (RE §4), so the statement "three conventions" is incomplete | DOC | L |
| D18 | `mathematical_formula_reference.md` l.119; comprehensive `.tex` l.222 | "Practically relevant: p_Holm < 0.05 and the 95 % lower bound > δ" | The code also requires Δ > 0, and the 95 % bound is **unadjusted** (`evaluate_10c.py:180-190`; RE F5). The Exp 10 report v1.2 l.346–364 states both correctly | DOC | L |
| D19 | `configs/temporal_features_experiment10_v1.yaml` l.66–69 | T-MARKOV H2/H5 state: "(5 levels)" | The code uses **6 levels** and adds "undefined gap". The 6th level coincides with START at lag 1 and is redundant with H_w (RC §6, I4). The Exp 10 report l.295–296, the formula reference l.148–149 and the comprehensive `.tex` l.298–299 correctly say 6 | IMPL (config vs code; harmless) | L |
| D20 | Exp 10 report and comprehensive tables: labels `T-MARKOV\|H1+T`, `H2+T`, `H5+T`; `docs/mathematical_notation_standard.md` l.43, rule 8; terminology l.41 | "+T always means … the aligned temporal set T_w" (6 + 2(w−1) columns) | T-MARKOV\|H_w+T conditions on **one** discretised variable: `t_in_stoppage` at w = 1, and the bin of Δτ_{t,1} at w ≥ 2 (RC §6, I5). The Exp 10 report l.284–297 describes the state correctly, but the label breaks the standard | DOC | L |
| D21 | `docs/model_and_feature_terminology.md` l.46 | "T-MARKOV is a back-off chain whose context includes a fixed gap bin" | At w = 1 the state is the stoppage indicator, not a gap bin (RC §6) | DOC | L |
| D22 | `docs/mathematical_notation_standard.md` l.71 | `𝓛_ε` clipped: "p ← max(p, ε)" | `clip(p_y, ε, 1−ε)` on the true-class entry only, with no renormalisation (RE §2). The two differ only for p_y > 1 − ε, which is numerically negligible. The formula reference, the comprehensive `.tex` l.155 and the unified files state the exact form | DOC | L |
| D23 | `results/unified_benchmark_audit_2026-12-07/training_objectives.md` l.3 | "For all discriminative families the per-row loss is the categorical cross-entropy" | RF is a discriminative family, but each tree minimises Gini impurity and RF has no global loss (RD §2.3). The same file's table row (l.18) and remark 4 (l.35–37) state this correctly, so the file contradicts itself | DOC *(hist.)* | L |
| D24 | `results/unified_benchmark_audit_2026-12-07/training_objectives.md` l.31–34 (remark 3); `model_definitions.md` l.18–19 | MARKOV/FREQ "maximise a (smoothed) … conditional-table likelihood in closed form"; FREQ is "equivalent to the MLE … with a symmetric Dirichlet(α) prior (posterior mean)" | Each table is the Dirichlet(α) **posterior mean**, which equals the MAP under Dirichlet(α+1), not an MLE. The **back-off composite maximises no single likelihood** (RC §1, §2 item 8). The training-objectives table row (l.11–12) is correct | MATH (imprecise) *(hist.)* | L |
| D25 | `results/unified_benchmark_audit_2026-12-07/training_objectives.md` l.28–30 | Regularisation-transfer remark is "negligible at the chosen C = 10" | The selected C was 10 for H1 and H2, but **1 in folds 1–3 and 10 in folds 0 and 4 for H5** (`tables/selection/MLR_H5.csv`) | DOC *(hist.)* | L |
| D26 | `docs/thesis/02_mathematical_framework.md` l.63–66 and `03_thesis_draft_methodology.md` l.134–136 *(hist.)* | "Training uses every transition of the training matches" (Protocol A) | Every canonical code path trains on the eligible 360-current rows only (Protocol B; RC §0, RD §0). The HMM is the one exception (D16). These texts are historical but carry no "historical / superseded" label inside them, and the errata does not list them | DOC *(hist.)* | L |
| D27 | `docs/thesis/02_mathematical_framework.md` l.284 *(hist.)* | Balanced accuracy is among the decision metrics | It exists only in evaluators V2 and M. The unified evaluator used by Exp 8–10 does not compute it (RE F8) | DOC *(hist.)* | L |
| D28 | Experiment 9 `experimental_protocol.md` l.14–16 | "All hyper-parameters / temperatures / λ are selected from the outer-training matches only (nested inner CV …, the OOB rows …, or the 6B/6C stopping subset)" | No outer data is used, which is correct. But "all hyper-parameters are selected" overstates what happens: XGB θ_A, MLR C = 10 and the MLP/LSTM candidate are **fixed a priori**. Only XGB rounds, neural epochs, α (HNB, SMARKOV), T (HNB-T) and λ (RF-mix) are selected (RD §1.4, §3.3, §4.4). The table rows l.38–41 and the comprehensive `.tex` l.143–144 and l.684–685 are accurate | DOC (ambiguous wording) | L |
| D29 | Experiment 9 `experimental_protocol.md` l.44, `report/experiment9_report.tex` l.112–114; comprehensive `.tex` l.386–387; formula reference l.225–226 | RF-mix λ (ω) is chosen by OOB strict log loss | This matches the code (RD §2.4). However, no Exp 9 document states that the OOB rows are **not match-grouped**. Chapter 10 (l.141–143) rejected OOB for exactly that reason. The unified "prior mixture" remedy R3 uses a **raw** prior and inner-CV λ, while Exp 9 uses a Laplace prior and OOB λ; the formula reference l.227 ("prior mixture") does not distinguish them (RD §8 #4, #5) | UNRES (design) + DOC (omission) | L |
| D30 | Experiment 9 `experimental_protocol.md` l.45 ("α by nested inner CV") | HNB α is selected by inner CV | In HNB-gauss cells that contain S-VIS, the inner pooled strict loss is +∞ for **every** α, so the tie rule returns α = 0.1 by default. HNB-hist chose the upper grid edge α = 3 in most spatial cells (RC I1, I3). No document reports this | IMPL (undocumented) | L |
| D31 | Comprehensive `.tex` l.322; formula reference l.171; Exp 9 protocol l.46 | κ (T) "fitted by inner CV" | This is correct. Not documented: α is selected first on the untempered loss and κ second, and the zeros that remain after scaling arise because κ is applied after `logsumexp_normalise` in probability space (RC §4, I2) | DOC (omission) | L |

No document was found that describes the Markov chain as interpolated or Kneser–Ney, that calls HNB "-T" temporal,
or that describes Markov, NB, RF, HMM or HNB as "trained by minimising cross-entropy". See §3.

---

## 2. Topic-by-topic findings

### 2.1 Training objectives (item 1)

**Count models.** No document describes MARKOV, NB, HNB or HMM as trained by minimising cross-entropy:
- `training_objectives.md` l.11–13 gives closed-form posterior means. For NB it states "generative likelihood …
  **not** the conditional likelihood" (OK).
- Chapter 02 §3 l.83–85 gives the Bayesian reading of Lidstone: posterior mean under Dirichlet(α), MAP under
  Dirichlet(α+1). This matches RC §2 item 8 (OK).
- Remaining imprecision: D24.

**HMM.** It is described only as "fitted by Baum–Welch". The pseudo-count makes the estimate a MAP under
Dirichlet(2) (RC §7). No document says so (D16).

**RF.** Correct in chapter 10 §12 (l.313–321), `training_objectives.md` row l.18 and remark 4: Gini, no global
objective, log loss only in selection (OK). The opening line of the same file contradicts this (D23).

**MLR objective normalisation.** All of the following agree with RD §1.3:
- chapter 02 §5 l.158–166;
- chapter 07 l.95–103;
- `model_definitions.md` l.64–77, `training_objectives.md` l.14 and remark 2, `mathematical_verification.md` V2;
- formula reference l.197–201;
- comprehensive `.tex` l.346–350;
- Exp 10 report l.220–226 (sum form with 1/(2C));
- the notation standard l.62.

The shared form is a mean over rows S = Σw plus ‖W‖²/(2CS), with the intercept unpenalised, and is equivalent to
Σ CE + ½‖W‖²/C. The statement that cell weights reproduce the row objective exactly also agrees (OK).

**XGB.** Chapter 05 l.98–119 matches RD §3.3: a sum loss, h = 2p(1−p) (verified factor 2), and γ = α₁ = 0 (OK).
The defects are D4 (unified "mean cross-entropy"), D9 and D10 (intercept / base_score) and D11 (wording of
`min_child_weight`).

**MLP/LSTM.** The following all correctly describe AdamW decoupled weight decay, explicitly "not an L2 penalty",
on weights only and not biases, with mean CE, no class weights and no label smoothing (RD §4.3, §5.3; OK):
- chapter 08 l.79–86 and chapter 09 l.165–198;
- `training_objectives.md` l.16–17;
- formula reference l.240–247;
- comprehensive `.tex` l.399–406;
- Exp 10 v1.2 l.245–249.

The Exp 10 v1.0 `.tex` l.221 ("weight decay 1e-4, Adam") was already corrected as audit finding A3 in v1.1/v1.2
(OK, superseded).

### 2.2 Markov back-off (item 2)

**Hard back-off, n_min = 20, one α at all levels, first order without threshold, then frequency.** This matches
RC §2 in all of the following (OK):
- `model_definitions.md` l.25–40, which explicitly says "not Katz … nor interpolated Kneser–Ney";
- formula reference l.129–138;
- comprehensive `.tex` l.276–286;
- chapter 05 l.172.

The limitations file of the unified benchmark (l.34–36) mentions interpolated or Kneser–Ney smoothing only as an
untried alternative (OK).

**START.** "START is an ordinary context symbol", and MARKOV-noSTART removes contexts of length ≥ 2 that contain
START. This matches RC §2 (OK).

**Order terminology.** The notation standard rule 1, the terminology registry l.39 and the comprehensive `.tex`
l.137 are correct. Exceptions: D5 and D6, which the errata does not list.

### 2.3 MLR|H1 versus MARKOV|H1 (item 3)

**Stated correctly as a limit or approximate identity** (OK):
- chapter 02 Claim 1 (exact under C = ∞, α = 0 and all cells positive) and Claim 2 (finite C shrinks toward
  softmax(b));
- `mathematical_verification.md` V3 ("in the unregularised limit … differ slightly", measured in
  `prediction_identity_checks.csv`);
- `model_definitions.md` l.42 and l.79–80;
- chapter 05 l.146–162.

**Stated as an identity:** D13 (comprehensive report, "coincide") and D14 (chapter 03, "theoretical
equivalence").

A nuance in chapter 02 l.217–221 is consistent with RD §1.6: at finite C, softmax(b) is the softmax of the
*unweighted mean logit across contexts*, not the marginal. Chapter 02 calls it "a data-driven base distribution"
(OK). The analogy "closer to a Dirichlet prior centred on the marginal" is an interpretation and is labelled as
such. No issue.

### 2.4 HNB "-T" and the duplication explanation (item 4)

**"-T" means temperature.** Stated correctly in:
- the notation standard l.66 and rule 8;
- the terminology registry l.43;
- Exp 9 protocol l.46;
- formula reference l.171;
- comprehensive `.tex` l.322–323.

No document uses "-T" for temporal features. The comprehensive `.tex` l.438 states "RF and HNB received no +T
run", which matches RC §4 (OK).

**Over-confidence explanation.** The current wording is "consistent with" a violation of conditional
independence (errata row D, comprehensive `.tex` l.525–527), which matches the evidence standard and RC M1/M2.
Experiment 9's `limitations.md` l.43 ("show the failure") is superseded by errata row D (OK).

The **specific mechanism** found in RC §4 is not documented anywhere:
- exact affine duplicates (`actor_distance_to_goal_line = 105 − x`, touchline = 34 − centre-line distance);
- deterministic functions of (x, y);
- nested counts;
- shared missingness;
- the 10⁻³ variance floor, which allows log-gaps above 745 nats.

This is an omission, not an error.

**HNB-hist|H_w = NB|H_w.** The comprehensive `.tex` l.626 states this equality. The master table confirms equal
strict 𝓛 for H1, H2 and H5, so the same α was chosen although the HNB grid is narrower (OK).

**HNB-gauss-T has 4 infinite cells** (comprehensive `.tex` l.615–616). This matches RC §4: 2 true-class zeros in
each of the 4 S-VIS cells (OK).

### 2.5 RF-mix (item 5)

The formula reference l.225–226, the comprehensive `.tex` l.386–387 and the Exp 9 report l.112–114 all give:
- the Laplace prior π^L = (n(c)+1)/(n_tr+K);
- the ω grid [1e-6, 0.1];
- selection by OOB strict log loss;
- an inner-CV sensitivity arm.

This matches RD §2.4 (OK). Open points: D29 (OOB rows are not match-grouped, and the definition differs from the
unified "prior mixture" R3).

`model_definitions.md` l.123–126 describes `reselect_mix1e-6` as a uniform mixture fixed a priori and applied
before selection. This matches RD §2.4 (OK).

### 2.6 Log loss and the other metrics (item 6)

**Strict log loss.** Natural log, pooled mean over all out-of-fold rows, +∞ on a true-class zero, with
`n_true_class_zero` reported. Correct in every document checked:
- chapter 07 l.175–176 and chapter 09 l.334;
- `log_loss_and_likelihood.md` §2;
- `evaluation_metrics.md` l.16;
- formula reference §1.1 and comprehensive `.tex` l.154 (OK).

**Clipped log loss.** ε = 2.22e-16, clip to [ε, 1−ε], true class only, no renormalisation. Correct in:
- `log_loss_and_likelihood.md` l.33–39;
- `evaluation_metrics.md` l.18;
- formula reference l.63–66 and comprehensive `.tex` l.155;
- chapter 10 l.279–281, l.296 (OK).

The notation standard is imprecise (D22). Not documented: the master table's historical `clipped_nll` is copied
from the strict value rather than recomputed (RE F6). This is equal in practice because those models have no
true-class probability below 2.2e-16.

**Clip-and-renormalise** is described as a model modification or remedy, not a metric
(`log_loss_and_likelihood.md` l.40–42). This matches RE §2 (OK).

**Brier score.** Unscaled sum over classes, range [0, 2], with /K stored separately. Consistent in:
- chapter 09 l.328;
- `evaluation_metrics.md` l.20–25;
- notation standard l.74;
- formula reference l.68 and comprehensive `.tex` l.156 (OK).

**ECE.** The three equal-width conventions E10 [a,b), E15-floor and E15-right (a,b] are correctly described in
the formula reference §1.4 and the comprehensive `.tex` Table "ECE conventions". This matches RE §4 and F2 (OK).
The Exp 9 protocol l.55 and the Exp 10 report l.598 ("15 bins") are correct (OK). Problems: the equal-mass
diagnostic is not counted (D17), and `build_master_results.py:99` labels E10 rows as "15 bins" (RE F3, code
comment only; the `ECE_CONV` table in the same script is correct).

**Macro-F1.** Over the fixed universe of 15 classes, with `zero_division = 0`. Consistent in:
- chapter 09 l.329–330;
- `evaluation_metrics.md` l.35;
- formula reference l.79–80 and comprehensive `.tex` l.175, l.181 (OK).

**Average precision.** Step-wise sklearn AP, not trapezoidal. Consistent in:
- chapter 09 l.332–333;
- `evaluation_metrics.md` l.45–50;
- formula reference §1.3 and comprehensive `.tex` l.182–189 (OK).

"Macro-AP (mean over 15 classes)" (`evaluation_metrics.md` l.50) is in fact a `nanmean` over the classes present.
The two are equal in the canonical population, where every class is present (OK).

**Bootstrap.** Ratio of sums over match multiplicities, seed 7, 1000 replicates, paired. Consistent in:
- chapters 05, 07, 09 and 10 §20;
- comprehensive `.tex` l.211–218 (OK).

The p-value definition is the problem (D1, D2). Chapter 10 l.485–487 already records the 0·∞ NaN issue of the
V2 evaluator (RE F7) (OK).

### 2.7 Hyperparameter selection in Exp 8/9/10 (item 7)

No checked document claims nested inner-CV selection of XGB/MLR/MLP/LSTM hyperparameters for Exp 8, 9 or 10. The
following correctly state "fixed a priori, only rounds or early stopping selected" (OK):
- Exp 10 v1.2 l.226 (MLR "C = 10 … fixed with no inner CV"), l.234–237 (XGB θ_A, rounds by inner lockstep
  boosters) and l.243 (MLP "Experiment 9 candidate");
- comprehensive `.tex` l.143–144 ("or fixed in advance by a registered protocol") and limitations l.684–685;
- formula reference l.203 and l.217–218;
- Exp 9 protocol l.38–41.

The only ambiguous sentence is D28. The general protocol statements in chapters 02 §8 (l.293–294) and 03 §5
(l.130–132) predate Exp 8 and refer to the tuned protocols of Exp 4–7 *(hist.)*.

### 2.8 HMM (item 8)

See D15 and D16.
- **Training population.** All canonical events, including events without a 360 snapshot. The Exp 9 report
  `.tex` l.117 discloses this implicitly. No document discusses it against the canonical rule "no extra training
  rows for non-spatial models". Whether this exploratory adaptation was approved is **UNRES**.
- **Convergence.** Experiment 9's limitations reports it (with the wrong description of the criterion, D15).
  The comprehensive report's limitations section and the formula reference do not mention it, although the HMM
  numbers appear in comprehensive Q1 and Q3 (l.484, l.524).
- **Window filtering.** The initial distribution (start distribution or stationary distribution, applied directly
  to the first observed state) and the zone emission at the last position only are correct in the formula
  reference l.178–189 and the comprehensive `.tex` l.332–342. This matches RC §7 (OK).

### 2.9 T-MARKOV (item 9)

- **State levels.** 6 levels in the code, the Exp 10 report, the formula reference and the comprehensive report.
  The config says 5 (D19).
- **"+T" label.** It conflicts with the notation standard (D20), and the terminology registry describes the
  state incompletely (D21).
- **Back-off and α.** The back-off order (with state, then history-only chain, then frequency) and α selected by
  inner CV (0.1–0.3) are consistent with RC §6. Exp 10 l.291 simplifies the chain to "back-off to shorter
  contexts", but the formula reference l.145 names the history-only fallback (OK).

### 2.10 Bootstrap `percentile_interval` −∞ bug (item 10)

It is **not acknowledged anywhere** (D3).
- The unified documents describe only the +∞ case and present it as tested.
- `mathematical_verification.md` V9 says "∞ − ∞ … counted". That is a different case: the bug concerns
  finite − ∞ = −∞, which the helper reports as +∞.
- Exp 8–10 are unaffected, because they report a CI only when all replicates are finite (RE §6).

---

## 3. Items checked and found CONSISTENT (coverage)

| Topic | Documents | Code reference |
|---|---|---|
| No class weighting, resampling, focal loss or label smoothing in any family | 07 l.101; 08 l.81; 09 l.172; 10 §8; `training_objectives.md` remark 6; `model_definitions.md` l.138 | RD §6, RC §0 |
| Cell (count) weighting reproduces the row objective exactly (MLR, XGB-5) | 05 §5; 07 l.105–111; `mathematical_verification.md` V1 | RD §1.3, §3.1 |
| sklearn intercept unpenalised; C acts as 1/λ on the summed loss | 02 §5; 07 §3; notation standard l.62; formula reference l.199–201 | RD §1.3 |
| 6A convergence check raises; unified and LBFGSMLR only log non-convergence | 07 l.120–122; Exp 9 limitations l.12–15; comprehensive `.tex` l.360–362, l.680–681 | RD §1.4, #7 |
| XGB Hessian factor 2; leaf weight −G/(H+λ); sum loss | 05 l.98–127; `training_objectives.md` l.15 | RD §3.3 |
| XGB rounds: lockstep inner boosters, pooled curve, refit with exactly M rounds, no rescaling | 05 §6; Exp 10 l.236–237; formula reference l.217–218 | RD §3.3 |
| XGB-H5 (Exp 5) cap behaviour disclosed (cap reached in 3 of 5 folds) | 05 l.253–257 | RD #11 |
| MLP/LSTM early stopping on 10 % of training matches; held inner fold never used for stopping; best epoch restored; epoch 0 incumbent | 08 §5; 09 §9; `training_objectives.md` remark 5 | RD §4.3, #14 |
| Neural and LSTM preprocessing fitted on all outer-training rows including the stopping matches; Exp 9 config text contradicts the code | comprehensive `.tex` l.397–398, l.682–683; formula reference l.237–238; Exp 10 l.252–255, l.840–843 | RD #6 |
| Exp 9 LSTM-fusion head differs from the 6C linear head | comprehensive `.tex` l.426–427; formula reference l.265; Exp 9 protocol l.41 | RD §5.2, #12 |
| MLP first layer as an embedding sum, initialised U(±1/√fan_in); float64 softmax of float32 logits | 08 l.65–69, l.86; `model_definitions.md` l.96–100 | RD §4.1–4.2 |
| RF: probability averaging, not voting; no softmax; bootstrap multiplicities as weights; zeros possible; strict selection +∞ with ties to the lower index | 10 §§5, 9–11, 18; `model_definitions.md` l.115–122; `mathematical_verification.md` V6 | RD §2.2–2.4 |
| RF degenerate strict selection disclosed | 10 l.429–440, l.614–616; `model_definitions.md` l.123–126 | RD #3 |
| NB: unsmoothed prior; V_j = 15 or 16; equals sklearn CategoricalNB; on H1 a per-class-smoothed chain | `model_definitions.md` l.46–60; `mathematical_verification.md` V5; formula reference l.151–157 | RC §3 |
| HNB hist and gauss factors, variance floor 10⁻³·pooled var, missing-value Bernoulli r_c | formula reference l.159–172; comprehensive `.tex` l.311–324 | RC §4 |
| SMARKOV states ZONE 9 / PRESS 4 / ZP 36, key (c_j, q) for j = w…1, then the history-only chain | formula reference l.140–147; comprehensive `.tex` l.288–297; Exp 9 protocol l.25–26, l.47 | RC §5 |
| FREQ Laplace α = 1 | formula reference l.127; comprehensive `.tex` l.273 | RC §1 |
| Temporal features: index ≤ index(e_t); missing gap ≠ zero gap; T_w has 6 + 2(w−1) columns | notation standard; terminology §4; Exp 10 §4; formula reference §5 | RD §1.1 |
| Softmax positivity stated as exact-arithmetic only, zero counts reported | errata row B; Exp 10 l.173–174; comprehensive `.tex` l.617 | RD §7, RE §1 |
| Exp 10 Holm, δ = 0.002, 90 % CI equivalence, (1+#)/(B+1) p-value | Exp 10 v1.2 l.320–365 | RE §6 |
| Diagnostic temperature κ estimated on out-of-fold rows, not applied; κ < 1 means sharpening | Exp 10 l.598–600, l.848–849; comprehensive `.tex` l.692–693 | RE §8 |
| Exp 7 V2 bootstrap NaN (0·∞) | 10 l.485–498 | RE F7 |
| Exp 6A/6B/6C/7 metric definitions = V2 evaluator, pooled not fold-averaged | 07 §5; 09 §11; 10 §12 | RE §1–5 |

---

## 4. Points not resolved by this audit

1. **D16 (HMM training population).** Whether training the exploratory HMM on non-360 events was approved
   needs the researcher's decision. Evaluation rows are unaffected.
2. **D15.** The per-iteration objective history is not stored in `meta.json`, so the actual final relative
   change of the 15 unconverged fold tasks could not be computed. The documented "1e-12" is inconsistent with
   the code's criterion, but its source was not found.
3. **D29.** The sign and size of the bias from selecting λ on OOB rows that are not match-grouped are unknown.
   A sensitivity arm exists (`fold_rf_lambda_inner_cv`), but its comparison with the primary rule is not cited
   in the checked documents.
4. **D3.** Only the affected rows of the unified `statistical_comparison.csv` were identified (RE F1). Whether
   any prose document quotes one of those inverted intervals was checked only for the files in scope.
