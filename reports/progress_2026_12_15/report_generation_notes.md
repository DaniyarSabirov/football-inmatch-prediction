# Report generation notes — 15 December 2026

## What was done

1. A read-only audit of the repository: protocol and configuration files, model source code, every result
   directory of the canonical experiments (baselines, 5, 5B, 6A, 6B, 6C, 7, unified benchmark, 8, 9), their
   audits and test logs, and the git history.
2. `build_report_assets.py` reads the result CSV files and writes `figures/` (10 figures, PDF + PNG) and
   `tables/` (9 LaTeX tables + 2 CSV helpers). It trains nothing, rebuilds no dataset and touches no
   final-test data. Rerun: `.venv/bin/python reports/progress_2026_12_15/build_report_assets.py`.
3. The LaTeX source `\input`s those tables; compiled with `latexmk -pdf` (TeX Live, pdfTeX).
   Result: 32 pages, no LaTeX errors, no undefined references or citations. Six small overfull boxes
   (≤ 24 pt) remain, caused by long file paths or wide cells; all were checked visually on rasterised
   pages and nothing is clipped. `Bachelor_Thesis_Progress_Report_2026-12-15.log` is the build log.
4. No existing file in the repository was modified (verified with `git status`: only `reports/` is new).
   Nothing was committed or pushed.

## Verification performed

- Every table in the PDF is generated from the CSV source; the class counts sum to 690,147 and the
  confusion matrices to 690,147 (assertions in the script).
- Statements of the form "best model under metric X" were checked by sorting the full Experiment-9
  `model_comparison.csv` (335 cells) for each metric.
- Derived quantities (relative improvements, perplexities, per-event likelihood ratios) were computed
  with Python from the CSV values, not by hand.
- The taxonomy was checked against `configs/actions15_360current_v1.yaml` and the protocol document; it
  equals the 15-class list in the assignment.
- The meaning of F0/H1/H2/H5 was taken from the feature code and the unified benchmark's
  `feature_definitions.md` (F0 = H1 = current event only; windows include the current event).

### Corrections made during drafting (caught by the verification step)

- Random forest in Experiment 9 uses scikit-learn's native NaN support, not mean imputation.
- Gaussian hybrid naive Bayes has zero true-class probabilities in 12 configurations (all containing
  S-VIS), not 3.
- Summed Experiment-9 wall-clock training time is ≈ 83 h, not 120 h.
- Experiment 9 has 16 variants of 9 families (not 13 variants).
- An unsupported statistic about Markov back-off levels was removed.
- The Holm statement was narrowed: the 9 MLP/LSTM/RF-mix comparisons are positive; the 3 HNB-hist ones
  are significant in the opposite direction.

## Missing evidence, unverifiable items and limitations of this report

- **Temporal features (clock/time) do not exist** in any experiment; the "Temporal" column of the model ×
  feature matrix is "not implemented", and no temporal-feature figure could be produced. The report
  explains that "temporal" information so far means the ordered event history H_w; Figures 2–4 and
  Table 7 cover that.
- **No final-test results exist.** Isolation of the 83 matches is supported by the repository's own
  assertions and audit logs (`data_access_audit.csv`, Exp. 9 population audit); this is internal evidence,
  not an external proof.
- **Supervisor meeting of 30 November:** only local notes say that materials were prepared (outside the
  repository); whether and how the meeting took place is not documented in the repository.
- **Pull-request status** of branch `experiments/unified-benchmark-audit` was not queried on GitHub; the
  branch tracks `origin/experiments/unified-benchmark-audit` at `2c2e28d`.
- **Historical experiments 1–3** are summarised only qualitatively; their numbers belong to other tasks
  and were deliberately not imported. Historical HMM results were not re-examined in detail.
- **Cross-experiment numbers:** Experiments 8/9 re-fit their history-only references under a reduced
  tuning protocol; the report always compares spatial models with the matched reference of the same
  experiment and states this explicitly. Exp. 9's RF-orig forests are not Exp. 7's forests.
- **Calibration figures** (reliability diagrams) and SHAP plots exist in the experiment directories but
  were not reproduced here, to keep the report focused; ECE values are reported in tables.
- **Literature:** only the seven references marked "verified online" in the repository's bibliography
  files are cited. The standard method references (Breiman, Chen & Guestrin, Hochreiter & Schmidhuber,
  etc.) were deliberately not added because they were not verified in the repository; add them from the
  publisher before using this text in the thesis.
- **Length:** 32 pages, above the requested 15–25, because all experiments of the period, the
  mathematical background and the source appendix were included.
- The XGBoost Hessian is described as "proportional to p(1−p)" (standard theory); the exact constant used
  inside XGBoost was not inspected in its source code.

## Counts for the completion summary

- Pages: 32. Tables: 14 (9 generated from CSV). Figures: 9 figure environments with 10 plots.
- Model families covered: 9 (FREQ, Markov incl. spatial Markov, HMM, MLR, naive Bayes incl. hybrid, random
  forest, XGBoost, MLP, LSTM incl. fusion head); 16 variants in Experiment 9.
- Completed canonical experiments documented: 10 (canonical baselines, 5, 5B, 6A, 6B, 6C, 7, unified
  benchmark, 8, 9); historical experiments 1–4 summarised in an appendix.
