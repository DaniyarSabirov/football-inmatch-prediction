# Final audit response: comprehensive results report (2026-12-17)

This document responds to six findings of an independent audit of
`Bachelor_Thesis_Comprehensive_Mathematical_Results_2026-12-16.pdf` (v1.0).

- **Method.** Each finding was checked against the code, the configurations and the stored results. No
  finding was assumed to be correct.
- **Restrictions honoured.** No experiment was started, no model was trained, and no final-test data was
  accessed. Nothing was committed or pushed. No historical metric, registered protocol or configuration was
  changed.
- **Numbers.** No numerical result changed. After the fix, the rebuilt master table differs from v1.0 only
  in the 18 `has_spatial` flags (finding 1) and the new `ece_convention` column.

## Outputs

**Preserved unchanged**
- `v1.0_original/` holds a byte copy of every v1.0 file.
- The v1.0 `.tex` and `.pdf` also stay in place.

**Corrected documents**
- `Bachelor_Thesis_Comprehensive_Mathematical_Results_2026-12-16_v1.1.{tex,pdf}`: 29 pages, compiled
  cleanly, every page inspected.
- `mathematical_formula_reference.md`: v1.1.
- `results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report_v1.2.{tex,pdf}`:
  notation only, errata E15–E19. Versions v1.0 and v1.1 are kept.

**Code and data**
- `scripts/build_master_results.py`: the `has_spatial` fix; a new `ece_convention` column; the deduplication
  rule and the 440 count written to the summary.
- Rebuilt outputs: the master CSV and `tables/master_summary.json`.
- New script `scripts/verify_ece_conventions.py`, which writes `tables/ece_convention_check.csv`.
- `scripts/make_report_tables.py`: the appendix caption now states the deduplication rule.

## Verdicts

| # | Finding | Verdict | Action |
|---|---|---|---|
| 1 | `has_spatial` false for abbreviated S configurations | **Confirmed** | Code fixed; 18 flags corrected |
| 2 | Notation inconsistent with the standard | **Confirmed** | Report, formula reference and Exp 10 report corrected |
| 3 | 17 duplicates with equal log loss but different ECE | **Confirmed as a fact; not an error** | Cause identified and reproduced; convention labelled; no metric overwritten |
| 4 | Decision metrics undefined; HMM initialisation | **Confirmed** (definitions missing; HMM description imprecise) | Definitions added; HMM stated exactly as implemented |
| 5a | "All results use 690,147 rows" | **Confirmed** (overstated) | Rewritten per group |
| 5b | "Temporal features use only records with index < index(e_t)" | **Confirmed** (inaccurate) | Corrected to ≤, because τ_t of e_t itself is used |
| 5c | "Post-hoc calibration has not been studied" | **Confirmed** (inaccurate) | Rewritten |
| 6 | 754 unique results and 60 configurations vs 440 combinations | **Confirmed** (clarification needed) | Rule stated; distinction made explicit |

## Evidence

### 1. `has_spatial` flag
- **Cause.** v1.0 set the flag only when the configuration contained `S-` or started with `S`.
  - The names `H1+S+T`, `H2+S+T` and `H5+S+T` use a bare `S` token, meaning S-GEO.
  - So do `H5+S+T-CLOCK` and `H5+S+T-GAP`.
- **Affected records.** 18 in total: H5+S+T 8, H1+S+T 4, H2+S+T 4, H5+S+T-CLOCK 1, H5+S+T-GAP 1.
- **Fix.** The token regex `(?:^|\+)S(?:$|\+|-)` is used, restricted to groups A and B.
- **Check after the rebuild.**
  - 896 rows; exactly these 18 flags changed.
  - 0 numeric values changed; record IDs and duplicate links are identical.
  - `has_temporal` was already correct.
- **Effect.** No figure or report table used the flag to select data. The coverage matrix is keyed by
  configuration name, so it was unaffected.

### 2. Notation

The v1.0 report and the formula reference deviated from `docs/mathematical_notation_standard.md` in these
places:

| v1.0 | Standard (v1.1) |
|---|---|
| counts C(u_j), C(u_j,c), N_c, N (training) | n(a_j), n(a_j,c), n(c), n_tr; N = evaluation rows only |
| HMM forward α_j, initial π_start, emission B | f_j, ρ (and stationary ρ^∞), Θ. α is the Lidstone pseudo-count and B the Brier score |
| RF mixture λ_mix | ω (λ is the L2 penalty); Laplace prior π^L |
| neural preprocessing φ(·) | s̃_t, t̃_t (φ is the window one-hot) |
| HNB missing probability ρ_c | r_c (ρ is the HMM initial distribution) |
| bootstrap count B | n_boot |
| model labels A, B in Λ^A − Λ^B | Λ^(1) − Λ^(2) |
| XGB γT_m, leaf weights w, M rounds | γ\|L_{r,c}\|, leaf values ϖ, n_round (w is the window). γ = 0 is fixed (`configs/spatial_features_experiment8_v1.yaml:58`) |
| RF M trees | n_tree |
| MLP embedding rows E_j | columns W¹_{·,j} (E_t is reserved) |
| p̂_{t,c} | p_{t,c} |

- **Exp 10 report v1.1.** It had the φ, B and A/B deviations and used p̂; all are fixed in v1.2 (errata
  E15–E18).
- **Consistency check.** The three documents were grepped for the old symbols. The remaining matches fall
  into three kinds:
  - φ used correctly, for the window one-hot φ(H_t^{(w)});
  - explicit "reserved for" remarks;
  - notes labelled "v1.0 wrote …" in the formula reference.

### 3. ECE differences between duplicate-linked records
- **Cause: three ECE implementations with different binning.** All are top-label ECE over equal-width bins.

  | Label | Binning | Evaluator | Used by |
  |---|---|---|---|
  | E10 | 10 bins, [a,b) | `src/sequence_models/evaluation_v2.py:87–110` | canonical baselines and Exp 4–7 |
  | E15-floor | 15 bins, floor(15·conf) | `scripts/unified_benchmark/calibration_summary.py:26–33` | unified history-only benchmark |
  | E15-right | 15 bins, (a,b] via `np.digitize(right=True)` | `scripts/spatial_experiment8/evaluate.py:56–83` | Exp 8 and 9; Exp 10 through `evaluate_10c` |

- **Reproduction.** `scripts/verify_ece_conventions.py` recomputes all three conventions from the stored
  unified predictions. It reproduces every stored value exactly (`tables/ece_convention_check.csv`).

  | Predictions | E10 | E15-floor | E15-right |
  |---|---|---|---|
  | MLR_H5 | 0.020095 | 0.030872 | 0.030872 |
  | MARKOV_H1 | 0.000541 | 0.000215 | 0.000215 |
  | MARKOV_H2 | 0.000681 | 0.000714 | 0.000702 |
  | MARKOV_H5 | 0.001684 | 0.001809 | 0.001776 |

  The example in the finding is explained: MLR|H5 is 0.020095 in Exp 6A (E10) and 0.030872 in the unified
  benchmark (E15-floor).
- **Why the records are linked anyway.** The deduplication rule compares log loss only (finding 6). So the
  17 linked pairs are the same predictions evaluated by different ECE code.
- **No metric was overwritten.**
  - Every record keeps its stored value.
  - The new column `ece_convention` records the binning.
  - `master_summary.json` reports `n_duplicate_records_with_different_ece = 17`.
- **Report.** The Q7 ranges in v1.0 were all E15-right values; they are re-verified and now labelled.
  - Counts: 26 history-based primary configurations each for XGB, MLP and LSTM-fusion.
  - Ranges: XGB 0.0002–0.0059, MLP 0.0016–0.0052, LSTM-fusion 0.0025–0.0065.
  - Values under different conventions are never mixed.

### 4. Decision metrics and HMM initialisation
- **Definitions added** to the report (§3) and the formula reference: accuracy, per-class precision, recall
  and F1, macro-F1, weighted-F1, AP and Shot AP.
- **Conventions**, taken from `src/unified_benchmark/evaluation.py` (docstring) and
  `src/sequence_models/evaluation_v2.py:43–50`; Exp 8–10 call the same evaluator:
  - the argmax decision breaks ties to the smallest id;
  - any 0/0 is set to 0;
  - macro-F1 averages over the fixed 15-class universe;
  - weighted-F1 uses weights N_c/N;
  - AP is the step-wise sum Σ(R_n − R_{n−1})P_n over distinct thresholds (`sklearn.average_precision_score`).
- **HMM** (`src/unified_spatial_experiment9/models_count.py:266–310`).
  - **Initial distribution.** It is ρ if the window's first observed event is the first of its sequence,
    and the stationary ρ^∞ of A otherwise.
  - **No transition before the first observation.** The initial distribution is applied *directly* as the
    prior on the state of the first observed event: f_{j0} ∝ π⁰ ⊙ Θ_{·,e}.
  - **Later steps** apply f_{j−1}A first.
  - START positions are skipped. The zone emission enters at the last position only.
  - **v1.0 wording.** "Filtering starts from π_start" did not say whether a transition is applied first.
    The implementation is internally consistent; only the description was imprecise.

### 5. Three statements
- **(a) Populations.** Only group A uses the full 690,147 rows.
  - Group B uses 690,110, 620,357 or 69,790 rows.
  - Historical experiments 1–4 used other tasks.
  - The status box now states this per group.
- **(b) Temporal cut-off.** `src/temporal_experiment10/features.py` (lines 10–15) uses e_t's own timestamp
  τ_t. Examples are T-CLOCK and Δτ_{t,1} = τ_t − τ_{t−1}.
  - The records used therefore have index ≤ index(e_t), not < index(e_t).
  - No record with a larger index is used, and neither is τ_{t+1}, the event duration, possession ids or the
    actual period length.
  - The Exp 10 report already stated ≤.
- **(c) Post-hoc calibration.**
  - Exp 9 evaluated temperature scaling for HNB (HNB-*-T). κ is fitted by inner CV and evaluated out of fold
    (`scripts/unified_spatial_experiment9/run_worker.py:123–165`).
  - Exp 10 computed a diagnostic temperature on out-of-fold predictions without applying it
    (`evaluate_10c.py:132–146`). It ranges from 0.988 to 1.009 over the 74 models
    (`final/model_metrics.csv`).
  - Corrected wording: post-hoc recalibration was not evaluated for MLR, XGB, MLP or LSTM. The Exp 10 report
    (v1.2, E19) now names the diagnostic κ.

### 6. Unique results and configurations
- **754 unique results.** This count is the output of the implemented rule in `build_master_results.py`.
  - Two records are duplicates iff they have the same variant, configuration, replicate and population, and
    strict log loss equal within 1e-9. When both values are infinite, the clipped log loss is compared.
  - The representative is the record with the most reported metrics, then the earliest experiment.
  - The rule is now stated in the report, in the appendix caption and in `master_summary.json`.
- **Unique result vs model fit.** A unique result is not an independent model fit: seed replicates and
  sensitivity variants count separately.
- **Known limitation of the rule.** Exp 7 and the unified benchmark hold the same RF-orig|H5 predictions in
  two records, which the rule does not merge.
  - Both have infinite strict log loss.
  - Exp 7 reports no clipped value; the unified benchmark reports 1.0719.
- **Configurations.** 60 is the number of distinct feature configurations in group A; 440 is the number of
  evaluated variant × configuration combinations. Across all groups there are 552 combinations.
