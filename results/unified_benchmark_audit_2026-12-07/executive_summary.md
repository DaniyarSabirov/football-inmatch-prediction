# Executive summary — unified benchmark audit (2026-12-07/08)

**Verdict: PASS WITH LIMITATIONS.** The canonical task, the data pipeline, the evaluator and
every model implementation were verified. Every historically reported value was reproduced
(77/77). All 22 family × window configurations were trained or re-used and evaluated on the
identical 690,147 rows and the same 5 match-grouped folds. The limitations are listed below and
in `limitations.md`; none of them invalidates the main table. Two points need care when the
results are presented:

- the random forest's primary result is strict +∞;
- the inherited tuning budgets differ between families.

## Main table (strict out-of-fold log loss, nats; `model_comparison.csv`)

| Family | H1 | H2 | H5 |
|---|---:|---:|---:|
| Empirical frequency (no history) | 1.596177 | | |
| Markov chain | 1.158502 | 1.067839 | 1.066915 |
| Multinomial logistic regression | 1.158504 | 1.112662 | 1.102970 |
| XGBoost | 1.158501 | 1.067605 | 1.051849 |
| MLP | 1.159045 | 1.069024 | 1.052670 |
| LSTM | 1.159182 | 1.068796 | **1.051465** |
| Random forest (primary, experiment-7 protocol) | 1.180469 | 1.075486 | **+∞** (2 rows with p(true) = 0) |
| Naive Bayes (categorical) | 1.158502 | 1.190239 | 1.281002 |
| *RF re-selected, λ = 10⁻⁶ a priori (diagnostic)* | *1.158641* | *1.068051* | *1.052679* |

H1 = current event only (historically "F0"). H2 = previous and current event. H5 = last five
events. Brier, accuracy, macro-F1, Shot AP and per-class metrics are in `model_comparison.csv` and
`per_class_metrics.csv`.

## Key findings

1. **Rows.** 799,951, 799,309 and 701,144 are scenarioD15 observations, transitions and evaluation
   rows. 690,147 are the canonical rows. The difference of 10,997 rows decomposes exactly:
   10,916 rows have a companion record as their current event (K2 9,397; K1 973; K3 546), and 81
   rows lose their only successor. No row is gained (`dataset_reconciliation.md`).
2. **Naming.** "F0" uses one observed event and is renamed **H1**. FREQ uses none
   (`feature_naming_mapping.csv`).
3. **Logistic regression is multinomial (softmax), not binary or one-vs-rest.** The gradient of an
   independent implementation of the objective is ≈ 10⁻¹². On H1 it is the saturated model, whose
   MLE is the first-order transition matrix. Hence "logistic_F0 = markov1" (ΔLL 2.5×10⁻⁶; same
   argmax on every row). On H2/H5 it is additive in the lags and falls 0.045–0.051 nats behind
   XGBoost.
4. **Log loss = cross-entropy = mean NLL.** Total conditional test log-likelihood = −N × log loss.
   All models are compared on identical rows, so these comparisons are equivalent. The clipped
   value is a labelled sensitivity number only.
5. **History.** H1→H2 gains about 0.09 nats in every flexible family. H2→H5 adds 0.016–0.017 for
   XGBoost, MLP and LSTM, but only 0.0009 for the Markov chain (sparse order-4 contexts).
6. **Top models on H5 are practically tied.** LSTM is ahead of XGBoost by 0.00038 nats (95 % CI
   0.00009 to 0.00069; LSTM better in 4 of 5 folds). XGBoost is ahead of MLP by 0.00082 (CI 0.00052
   to 0.00114). These are statistically detectable but practically negligible differences.
7. **Random forest.** The strict +∞ is genuine: in fold 2 a Shot after an extra-time kick-off pass
   gets p = 0 under every seed. Smoothing the selected forest removes the +∞ (1.07183) but leaves a
   0.020 gap. **That gap is caused by the selection rule.** Strict inner log loss rejects every
   deep forest that has a single inner zero. If a tiny mixture is fixed before selection, RF
   re-selects candidate F and reaches 1.05268 on H5. This is level with MLP and 0.0008 behind
   XGBoost. The re-selection is a post-hoc diagnostic, and it **corrects an earlier draft of this
   audit**, which had said that the zeros did not explain RF's rank.
8. **Naive Bayes** equals the Markov chain on H1. With more lags it becomes over-confident
   (H5: confidence 0.693 vs accuracy 0.590) and has the worst log loss (1.281). Its highest
   macro-F1 (0.154) is a side effect of that mis-calibration.

## Errors found

- **Historical code:** no computational error was found. The issues are naming (F0) and
  undocumented modelling choices (markov2 handles sequence starts by back-off; this is reproduced
  exactly and differs from the unified H2 by 0.00023).
- **New audit code:** 11 defects were found and fixed (`code_changes.md`). Among them is one
  **wrong scientific conclusion** in an earlier draft (the RF item above), now corrected and
  stated explicitly.

## Integrity

- The 83 final-test matches were never loaded; only their ids are used, to assert absence.
- Raw data, historical code, configurations and results are unchanged, which the pre/post SHA-256
  snapshots confirm (`post_audit/`).
- Nothing was committed or pushed.
- Details are in `audit_report.md` §Integrity and `audit/independent_audit.csv`.
