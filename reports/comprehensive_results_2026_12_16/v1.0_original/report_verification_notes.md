# Report verification notes (2026-12-16)

These are the checks run on the comprehensive report, its CSV deliverables and the Exp 10 v1.1 report. All
checks are read-only.

## 1. Restrictions honoured
- **No experiment was started, and no model was trained or refitted.** The two verification scripts
  (`verify_a6_inference.py`, `verify_a7_paired.py`) read stored per-match losses and stored predictions only.
- **No final-test data was accessed.** No script reads `results/markov_hmm_pilot/split_manifest.json` or any
  final-test match. All populations are the 304 development matches.
- **No historical numerical result was modified.**
  - Exp 10 v1.0 is unchanged; v1.1 is a separate file.
  - The registered YAML configurations are unchanged, including the inconsistent Exp 9 comment, which is
    recorded in the errata only.
  - `git diff` on tracked files is empty.
- **Nothing was committed or pushed.**

## 2. Traceability (automated)

| Check | Result |
|---|---|
| Every group A row has n_rows = 690,147 | PASS |
| Group B rows are only on the subsets 690,110 / 620,357 / 69,790 | PASS |
| Master rows per source file = source rows: Exp 9 `model_comparison.csv` 335/335, Exp 10 `model_metrics.csv` 74/74, Exp 8 `model_comparison.csv` 46/46, unified `all_configurations_metrics.csv` 61/61 | PASS |
| Every one of the 120 filled cells of `unified_main_comparison.csv` equals a group A master value (tolerance 1e-12, or both infinite) | PASS (0 untraced) |
| All 8 confirmatory Δ and 95% CIs printed in the TeX equal `final/confirmatory_comparisons.csv` (4 d.p.) | PASS |
| All 15 Δ_S values and CIs printed in Table 5 equal the Exp 9 `tables/statistical_tests.csv` | PASS |
| Every `duplicate_of` points to an existing record | PASS |
| A6 reproduction: max \|ΔΔ\| = 2.25e-15, max \|ΔCI\| = 3.8e-16 | PASS |

**Hand-checked numbers.** Each number in the text of sections Q1–Q8 was checked against the master CSV or the
cited source. The check found and corrected these draft errors before compilation:
- the w = 2 → 5 gains;
- the SMARKOV range (0.016–0.073, not 0.077);
- the group shares (40–78%);
- the seed-replicate count;
- the RF-mix versus RF-orig difference, which is not uniformly < 1e-5 but ranges from −0.022 to +0.009;
- the ECE ranges;
- the per-class F1 values;
- the HNB-hist Δ_S annotation in a figure, corrected to −2.83 to −2.85.

## 3. Formulas checked against the code

| Model | Code location | Checked elements |
|---|---|---|
| MARKOV | `src/unified_benchmark/fast_models.py:71–115` | first-order table, levels j = 2..w, n_min = 20, START as a symbol, longest-first |
| NB | `fast_models.py:118–143` | π_c = N_c/N without smoothing; V_j = 16 / 15 |
| HNB | `src/unified_spatial_experiment9/models_count.py:127–197` | bins, missing level, Gaussian missing factor ρ_c, variance floor |
| SMARKOV / T-MARKOV | `models_count.py:220–262` | levels j = w..1 keyed with state, fallback to MARKOV |
| HMM | `models_count.py:266–310` | stationary start, filtering, (αA)B prediction, zone emission |
| MLR | `src/spatial_experiment8/models.py:222–283` | objective scaling 1/(2Cn), unpenalised intercept, gtol 1e-6, 3,000 cap |
| MLP / LSTM-fusion | `src/unified_spatial_experiment9/models_neural.py:57–125` | embedding-sum first layer, dropout placement, one-hot LSTM input, fusion head, AdamW groups |
| Preprocessor φ | `src/spatial_experiment8/models.py:64–110`; `scripts/unified_spatial_experiment9/run_worker.py:320` | mean / sd / partial-missing indicators / one-hot; fitted on all outer-training rows |
| Metrics | `src/unified_benchmark/evaluation.py:74–130`; `scripts/temporal_experiment10/evaluate_10c.py:49` | clipped log loss with machine ε and no renormalisation; 15 ECE bins |

The XGB and RF settings were taken from `configs/unified_spatial_benchmark_experiment9_v1.yaml` and the
protocol strings of the result files. The library internals of XGBoost and scikit-learn were not
re-inspected.

## 4. Notation (docs/mathematical_notation_standard.md)
- The target is written y_t := e_{t+1} throughout. The new documents contain no `y_{t+1}`, except where they
  quote the v1.0 error.
- Windows are oldest first, and order = w.
  - A source label "order-4 back-off" (unified benchmark) is rewritten in the master CSV as "back-off chain of
    maximum order 5 (historical label: order-4)".
  - "order-1 back-off" for the superseded noSTART rule is correct under the standard: it conditions on e_t
    alone.
- Symbol fixes:
  - the logits z_{t,c} no longer collide with the zero-gap indicator, which is now o_{t,i};
  - q_t is used only for the HMM state, and T-MARKOV uses ζ_t;
  - the MLR intercept is b_c;
  - the AdamW decay is λ_wd, distinct from the L2 penalty λ;
  - the RF mixture weight is λ_mix.
- Log losses are labelled strict or clipped. exp(Δ𝓛) is called a likelihood ratio, never an accuracy.
- Exact-zero counts are reported as n_0.
- Causal language:
  - temporal gains are described as "consistent with" annotation conventions;
  - the NB and HNB failures are described as "consistent with" violated independence. No isolating experiment
    was run.

## 5. Population separation
- Group A, group B and the 10 historical task groups are separate in the CSV (`comparability_group`) and in
  three separate appendix tables.
- The main text uses only group A values. The single exception is the missing-data rate (69,790 rows), which
  is a population count, not a result.

## 6. Counts reported

| Quantity | Value |
|---|---|
| Master rows | 896 (754 unique) |
| Group A rows | 644 (502 unique) |
| Group B rows | 106 |
| Historical rows | 146 |
| Families (group A) | 9 mathematical families, 10 labels including "LSTM (head only)" |
| Variants (group A) | 25 |
| Distinct configurations (group A) | 60 |
| Infinite strict results (group A, unique) | 49 |
| Figures | 10 |

## 7. Compilation and visual inspection
- The comprehensive report compiles with pdflatex in 3 passes, with no errors and no overfull boxes, to
  **26 pages**.
  - All 26 pages were rendered with Ghostscript at 70 dpi and inspected, with the appendix at 130 dpi.
  - Three badly justified paragraphs (long `\texttt` paths) were set ragged-right and re-checked.
- Exp 10 report v1.1 compiles to **18 pages**. Of the changed pages, 5, 6 and 15 were rendered and inspected
  visually. Pages 1, 7, 14 and 18 were checked by text extraction (the inserted text is present) but were not
  visually rendered.
- Underfull-box warnings come from narrow `p{}` columns in the appendix longtables. They are cosmetic only.

## 8. Known limitations of this report
- The neural preprocessing limitation (A4) was not quantified: that would require retraining.
- The paired post-hoc comparisons (A7) were not registered. They are descriptive.
- Prediction checkpoints used by `verify_a7_paired.py` are large local artefacts. They are not hashed in
  `source_manifest.md`.
