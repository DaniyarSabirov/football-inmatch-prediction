# Thesis documentation (since the supervisor meeting of 2026-11-16)

> **Canonical task since 2026-11-19:** `actions15_360current_v1`. See
> `docs/canonical_prediction_protocol.md`. The documents below describe experiment 4,
> which used the historical `scenarioD15` task with all-transition training (Protocol A);
> its numbers are historical reference points. The mathematical framework (02) applies
> unchanged to the canonical task.

| File | Content |
|---|---|
| `00_repository_and_taxonomy_audit.md` | repository analysis; the verified 15-class taxonomy (names, ids, order, sources); inconsistencies; leakage review |
| `01_data_preparation_history.md` | data source, match exclusions, coverage, alignment, orientation, team identity, cleaning, leakage audits, visualization, with sources and evidence labels |
| `02_mathematical_framework.md` | notation; Markov chain; softmax regression; cross-entropy; Markov ↔ logistic equivalence (Questions A–C); evaluation |
| `03_thesis_draft_methodology.md` | academic draft text for the methodology chapter; completed experiment 4 vs planned work |
| `04_feature_engineering_roadmap.md` | feature groups F1–F6, feature audit rules, model families (Question E), factorial design (Question F), next experiment |
| `05_xgboost_gradient_boosting.md` | experiment 5 (canonical task): XGBoost objective and softmax, XGB-F0 / XGB-H5 features, relation to Markov chains and logistic regression, count-weighted cells, nested CV |
| `06_xgboost_h2_controlled_comparison.md` | experiment 5B (canonical task): XGB-H2 vs. Markov 2 with identical information, decomposition of the XGB-H5 gain, limitations |
| `07_logistic_regression_h5.md` | experiment 6A (canonical task): MLR-H5, position-specific one-hot softmax regression on the XGB-H5 history; paired comparison with XGB-H5, Markov 2, logistic F0; coefficient interpretation, limitations |
| `08_mlp_h5.md` | experiment 6B (canonical task): MLP-H5, ReLU network on the same history; nested CV with training-only early stopping, reproducibility controls, comparison with MLR-H5 and XGB-H5, limitations |
| `09_lstm_h5.md` | experiment 6C (canonical task): LSTM-H5, stateless recurrent network on the same history; gate equations, BPTT, parameter counts, same stopping subsets and seeds as MLP-H5, independent NumPy reference, comparison with MLP-H5, XGB-H5, MLR-H5, limitations |
| `10_random_forest_h5.md` | experiment 7 (canonical task): RF-H5, Random Forest (bagging of randomised Gini trees) on the same history; bootstrap multiplicities, leaf probabilities and probability averaging, exact zero probabilities and the unclipped canonical log loss (prespecified clipped sensitivity), nested CV, independent tree-array reconstruction, comparison with XGB-H5, LSTM-H5, MLP-H5, MLR-H5, limitations |

**Experiment results:**
- **Experiment 4 (this phase).** `results/logistic_regression_f0_2026-11-17/README.md`.
- **Historical.**
  - Experiment 1: `results/markov_hmm_pilot/`, 8 classes;
  - Experiment 2: `results/markov_hmm_cost_sensitive_v2/`;
  - Experiment 3: `results/context_aware_event_prediction_v3/`.

  These are preserved unchanged.
