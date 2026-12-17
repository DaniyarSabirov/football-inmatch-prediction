# Proposed Experiment 10 protocol: physical-time features (PROPOSAL — not registered, not started)

## 0. Task and invariants (unchanged)

**Task.** `actions15_360current_v1`:
- K = 15 classes, companion rules K1–K3, Protocol B rows;
- order by StatsBomb `index`; period 5 excluded; Ball Receipt* excluded;
- Tier B: 304 matches, N = 690,147 eligible rows;
- experiment 2's 5 match-grouped folds; the 83 final-test matches untouched.

**No new `task_version` is needed.**
- Rows and targets are unchanged.
- Time since earlier records is already an *allowed* feature under protocol §5: "canonical or raw records earlier in the stream (e.g. … the time since the previous record)".
- Experiment 10 adds a **feature-set version** (`temporal_v1`) and a new registration file. `configs/actions15_360current_v1.yaml` is not edited.

**Same rows for every model.** τ_t exists for 100% of rows, so every eligible row gets temporal features. Missing lags occur only where H_w already contains `<START>`. All comparisons are therefore on *identical rows* (temporal_data_audit.md §4).

## 1. Prediction moment and information cutoff

**Event-conditioned prediction.** Prediction is made after the annotation of e_t is known: its class, its location and its 360 snapshot. This is **event-conditioned next-event classification, not real-time forecasting**. The information set is:

> 𝓕_t = {all canonical and raw records with StatsBomb index ≤ index(e_t), restricted to fields that describe the *start* of each record} ∪ {snapshot of e_t}

**Not available at the cutoff.**
- outcome, end_location, recipient, related_events, duration (they describe the end of e_t);
- possession ids;
- anything with index > index(e_t), even when its timestamp equals τ_t.

**Allowed at the cutoff.** τ_t (the start time of e_t) is in 𝓕_t, and so are past timestamps.

**Forbidden temporal quantities:**
- τ_{t+1} − τ_t (target-derived; already in `FORBIDDEN_RAW_FIELDS` as `time_to_next_event_seconds`);
- `duration`;
- the actual length of the current period;
- time to period end;
- future possession length;
- the final score;
- records with index > index(e_t) and the same timestamp (7.9% of rows have one);
- any normalisation or binning fitted on validation rows or on whole matches.

## 2. Objective and research structure

**Objective.** Estimate P(y_t = c | H_t^{(w)}, 𝐬_t, 𝐭_t^{(w)}) and quantify the *incremental* log-loss value of physical time:
- Δ𝓛_T(m,w) = 𝓛_m(H_w) − 𝓛_m(H_w+T_w);
- Δ𝓛_{T|S}(m,w) = 𝓛_m(H_w+S) − 𝓛_m(H_w+S+T_w).

**Proposed structure.** This is a simplification of ChatGPT's 10A/10B/10C/11.

| Stage | Content | Training? |
|---|---|---|
| **10A** | Temporal data audit (done in this review); feature cards; implementation; mandatory tests (§9); registration file frozen **before** any model sees temporal features | no |
| **10B** | Pilot = the first 16 fold tasks of 10C, run first as an engineering gate (reproduction check + XGB/MLR H5 cells). Its results are **kept** as part of 10C and **must not** change the registered features. | yes |
| **10C** | Main experiment (§6) | yes |
| **11** | Match context G-SCORE; separate registration | later |

**Why the pilot is not a separate design stage.** If pilot results were used to redesign the features (choose windows or bins), the main experiment on the same folds would be biased by that selection. Any change after the pilot needs a new registration and must be labelled exploratory.

## 3. Hypotheses (review of ChatGPT H1–H6)

**Confirmatory family** (Holm across 8 tests), m ∈ {MLR, XGB, MLP, LSTM}, w = 5:

| ID | Replaces | Null | Alternative | Decision rule |
|---|---|---|---|---|
| C1(m) | H1 | Δ𝓛_T(m,5) = 0 | Δ𝓛_T(m,5) ≠ 0 | paired match-bootstrap CI; Holm-adjusted p (two-sided) |
| C2(m) | H2 | Δ𝓛_{T\|S}(m,5) = 0 | Δ𝓛_{T\|S}(m,5) ≠ 0 | same |

**Practical-relevance margin δ.** Each C-test is also reported with an equivalence statement:
- "|Δ| < δ" is established if the 90% CI lies within ±δ (TOST);
- **proposed δ = 0.002 nats**, a decision for the researcher. It is about the size of the S-VIS increment over S-GEO in Exp 9 (≤ 0.002 nats).
- A **negative result is therefore a reportable outcome**: "time adds less than δ".

**Review of ChatGPT's hypotheses.**

| ChatGPT | Assessment | Reformulation |
|---|---|---|
| H1 time beyond event history | Meaningful, testable; "beyond history" depends on w | C1, primary at w = 5; w = 1, 2 descriptive |
| H2 time beyond spatial | Meaningful, testable | C2 |
| H3 different intervals have different relevance | Too broad; "relevance" is undefined; per-lag importances are confounded by correlated lags | Exploratory: lag-drop ablation in XGB (drop ℓ_{t,1} vs drop ℓ_{t,2..4}), reported descriptively |
| H4 depends on family and class | Two hypotheses in one; "may" is unfalsifiable | E1: family heterogeneity = spread of Δ𝓛_T(m,5) across m (descriptive). E2: per-class decomposition Δ𝓛 = Σ_c (N_c/N) Δ𝓛^{(c)} by true class (descriptive) |
| H5 log loss may improve without accuracy | Not a hypothesis ("may" is always true); compatible with both outcomes | Report Δaccuracy, Δmacro-F1 and ΔBrier next to Δ𝓛; no test |
| H6 clock vs tempo capture different aspects | Vague | E3: group ablation in XGB on H5+S: Δ(T-CLOCK only), Δ(T-GAP only), Δ(both); report the interaction Δ_both − Δ_clock − Δ_gap |

## 4. Event history versus temporal history

| Design | Definition | Problem |
|---|---|---|
| A fixed | Every H_w gets 4 gaps | H1+T sees the timing of 4 events whose types are hidden. Gaps encode the class pair (45.4% of log-gap variance). Δ𝓛_T(H1) would mix "time" with "hidden history". **Rejected as the primary design.** |
| **B aligned (primary)** | T_w = T-CLOCK ∪ T-GAP(w): w − 1 gaps for H_w (H1: clock only; H2: 1 gap; H5: 4 gaps) | Clean: "time of exactly the events already in the window". Meaning of H1/H2/H5 unchanged. |
| C separate (probe) | H_{w_e} + T^{(w_τ)} with w_τ = 5 fixed | Answers "how much does timing substitute for type history". Run as an XGB probe for w_e ∈ {1,2}, labelled `H1+T^(5)` and `H2+T^(5)`. |

## 5. Features (T_w)

See `proposed_model_and_feature_terminology.md` §4.

- **T-CLOCK:** 3 period dummies, τ_t, in_stoppage, stoppage_elapsed (6 columns).
- **T-GAP(w):** for i = 1…w−1:
  - ℓ_{t,i} = log(1 + Δτ_{t,i}/τ_0), with τ_0 = 1 s stated explicitly;
  - the indicator 1[Δτ_{t,i} = 0].

  So T-GAP(5) has 8 columns.
- **Missing lags** (period start): NaN for XGB (native missing); value 0 plus the existing `<START>` one-hot for MLR/MLP; mask 0 for LSTM.
- **Not in the primary set:**
  - T-TEMPO: arbitrary windows, it reaches outside the event window, and it is largely a function of gaps;
  - T-POSS: forbidden fields;
  - match_minute and period_progress: redundant or leaking.

**Learned preprocessing.** Standardisation of τ_t, ℓ and stoppage_elapsed is fitted on the outer-training rows only. This extends the Exp 8 `SpatialPreprocessor` pattern. No temporal binning is learned from data.

## 6. Models

**MLR.** z_{t,c} = b_c + β_{H,c}ᵀ φ(H) + β_{S,c}ᵀ 𝐬̃ + β_{T,c}ᵀ 𝐭̃, with C = 10 fixed (Exp 8 primary).
- **Interpretation.** Only differences β_{c,j} − β_{c',j} are identified, as log-odds effects: ∂ log(p_c/p_{c'})/∂x_j = β_{c,j} − β_{c',j}.
- **Sign of the effect on a probability.** ∂p_c/∂x_j = p_c (β_{c,j} − Σ_k p_k β_{k,j}). So the sign of a probability effect depends on all classes and on the operating point. A positive β is not an unconditional or causal effect.
- **Additivity.** MLR is additive: it cannot represent "a long gap matters after a Foul but not after a Pass". It is kept as the additive reference; no interactions are added.

**XGB.** The θ_A hyperparameters are fixed and the number of rounds is chosen by inner CV (Exp 8 primary).
- Trees are invariant to monotone transforms of a feature, apart from histogram binning, so log versus raw seconds does not matter.
- Interactions of time × event type × space are available through depth.

**MLP.** Uses the fixed candidate F. The input is concatenated as [one-hot(H); 𝐬̃; 𝐭̃], and the first layer widens by d_T. No architecture change.

**LSTM.** Uses candidate F.
- The step for event e_{t−w+j} gets [embedding(e); ℓ_{into}; 1[zero]; mask], where ℓ_{into} is the log gap from its predecessor *within the window*.
- The oldest step has no in-window predecessor. Under Design B its gap input is 0 with mask = 0, which avoids reaching outside the window.
- `<START>` padding steps get gap 0 and mask 0.
- T-CLOCK is concatenated after encoding, with 𝐬̃ (late fusion, as Exp 9 does for space).
- **Time-aware recurrent cells** (e.g. decay gates) are not justified at w ≤ 5: the gaps are explicit inputs and the sequence is short.

**T-MARKOV (exploratory reference).** A back-off chain over the state (H_w context, b(Δτ_{t,1})).
- Bins are fixed a priori: {0}, (0,1], (1,3], (3,10], > 10 s.
- *Needs verification:* whether `SpatialMarkov` accepts an arbitrary discrete state without code changes.

**Out of scope.** Semi-Markov models and temporal point processes model *when* the next event occurs. Using them for the class requires either marginalising over the next event time (which reduces to classification) or conditioning on τ_{t+1} (leakage). They do not answer the thesis question.

## 7. Matrix and plans

The exact rows are in `proposed_experiment10_matrix.csv`. Fold tasks per plan:
- **Pilot:** 16.
- **Main:** 180, comprising:
  - 120 core tasks (4 families × 6 +T configs);
  - 10 XGB group ablation;
  - 10 Design C probe;
  - 40 neural seed replicates;
  - plus T-MARKOV, which takes seconds.
- **Extended:** about 300.

**Baselines (H_w, H_w+S-GEO).**
- They are **not retrained**: the stored Exp 8 (MLR/XGB) and Exp 9 (MLP/LSTM) out-of-fold predictions are reused.
- The pilot retrains XGB H5+S-GEO on fold 0 as a reproduction check.
- If the check fails, every baseline is retrained in the same environment, and the main plan grows by 120 tasks.

**Hyperparameters.** They are fixed at the incumbent values. This is a *feature ablation under fixed hyperparameters*: it answers "does T help the registered model". Tuning could favour the larger input either way. A tuned comparison (equal budgets, nested CV) is an extended-plan item.

## 8. Evaluation

**Metrics.** Use the single evaluator `src/unified_benchmark/evaluation.py`:
- **Primary:** strict 𝓛 (nats per row).
- **Secondary:** clipped 𝓛_ε, Brier, accuracy, macro-F1, weighted-F1, per-class precision and recall, Shot AP, ECE.

**Infinite strict 𝓛.** Report the number of zero true-class probabilities. If any occur, the strict Δ is undefined: report the clipped Δ and flag the cell (Exp 7/9 convention).

**Inference.**
- **Paired match bootstrap:** 1,000 replicates, seed 7, 304 matches resampled. Output: the Δ estimate, a 95% percentile CI and a 90% CI for TOST.
- **Multiplicity:** Holm over the 8 confirmatory tests; everything else is exploratory and unadjusted.
- **Weighting:** row-weighted 𝓛 (primary) and match-weighted 𝓛 (mean of per-match means; secondary). The two differ when long and short matches respond differently.

**Limits of inference.**
- **Overlapping training sets.** The match bootstrap resamples evaluation matches *given* the 5 trained models. It ignores training-set variability and the correlation induced by overlapping training sets, so CV-based uncertainty is understated (Nadeau & Bengio, 2003, *Machine Learning* 52(3); entry in `results/unified_benchmark_audit_2026-12-07/references.bib`, not re-verified here).
- **Seed variance.** Neural seed variance is reported separately from the 2 seed replicates.
- **Wording.** Write "Δ = x [CI]"; never "significant because N is large".

**Development-selection bias.** Experiments 1–9 selected the task, H5, S-GEO, the families and the hyperparameters on these same 304 matches and folds.
- Within-family paired Δ𝓛_T with frozen hyperparameters and pre-registered T is *less* exposed to this bias, but absolute 𝓛 levels are optimistic.
- Only the final test can remove the bias. A pre-registered final-test evaluation of a small set (e.g. XGB H5+S vs H5+S+T) needs separate approval.

## 9. Test plan (implementation stage 10A)

**M** = mandatory before any training, **R** = recommended.

| # | Test | Level |
|---|---|---|
| 1 | Timestamp parsing `HH:MM:SS.fff` → seconds; round trip; all 1,241,255 development records parse | M |
| 2 | Units: τ in seconds; ℓ(0) = 0; ℓ(e − 1) = 1 with τ_0 = 1 s | M |
| 3 | Gap indexing: ChatGPT example → (0.5, 5.0, 0.5, 2.0), D = 8; i = 1 is the latest gap; oldest-first column order matches φ(H) | M |
| 4 | Identical timestamps: zero gap gives an indicator of 1; no division by gap | M |
| 5 | Missing history: rows with fewer than w−1 predecessors give NaN (XGB) or 0 with mask (others), exactly where H_w has `<START>` | M |
| 6 | LSTM alignment and padding: the step's gap belongs to the step's event; oldest-step and padding masks are 0 | M |
| 7 | Period and match boundaries: no gap crosses a sequence; τ resets; period 5 is absent | M |
| 8 | Possession: no possession field is read (static check against `FORBIDDEN_RAW_FIELDS`) | M |
| 9 | Windows (if T-TEMPO is used): index-based, same sequence, exposure min(W, τ_t) | M (if used) |
| 10 | Causality via forbidden fields: no use of `duration`, `time_to_next_event_seconds`, actual period length or any record with index > index(e_t) | M |
| 11 | Prefix invariance: features for e_t computed from the full match equal those from the prefix truncated after index(e_t), for all rows of ≥ 20 development matches | M |
| 12 | Future perturbation: randomly shift timestamps of, permute types of, or delete records with index > index(e_t); features at t are unchanged | M |
| 13 | Row alignment: feature table keys (match, period, index) equal the canonical eligible rows exactly (N = 690,147, same order); dataset hash of the keys | M |
| 14 | Train-only preprocessing: scaler statistics come from outer-training rows only; changing validation rows leaves them unchanged | M |
| 15 | Determinism: two builds give byte-identical feature files (SHA-256) | M |
| 16 | Probability normalisation: rows sum to 1 ± 1e-9 and there are no NaN; zeros are counted | M (existing evaluator) |
| 17 | Model compatibility: smoke fit of each family on fold 0 with 1% of the rows | M |
| 18 | Final-test isolation: `assert_no_final_test` on every loaded table | M |
| 19 | Reproduction: XGB H5+S-GEO fold 0 matches the stored predictions | M (pilot gate) |
| 20 | Feature cards: the distribution of every column matches `temporal_data_audit.md` | R |

**Limitations of tests 11–12.** They prove that the *code* reads no later records. They cannot detect:
- leakage already present in the *values* of past records, e.g. timestamps or locations that annotators revised using later information;
- leakage through shared preprocessing across folds (test 14 covers that).
