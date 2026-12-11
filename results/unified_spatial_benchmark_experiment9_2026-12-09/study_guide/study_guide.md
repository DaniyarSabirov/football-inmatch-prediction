# Study guide — Experiment 9: does space help every kind of model?

This guide explains, step by step, what experiment 9 does, why, and how to read its numbers. It assumes you
know experiment 8 (spatial features) and the canonical task `actions15_360current_v1`. The numerical results
are in the report (`report/experiment9_report.pdf`) and in `model_comparison.csv`; Section 9 explains how to
read them.

## 1. The question
Experiment 8 showed that spatial features of the current 360 snapshot reduce the next-event log loss of
XGBoost and multinomial logistic regression. Experiment 9 asks whether that conclusion depends on the model
family. Every family (frequency, Markov, naive Bayes, logistic regression, gradient-boosted trees, random
forest, MLP, LSTM, plus discrete spatial Markov chains and an exploratory HMM) is evaluated on the same rows
and folds, with and without the same spatial information. The protocol does not favour either side.

## 2. The prediction problem in one formula
For every canonical row (the current event e_t has a usable 360 snapshot s_t) we predict

  p_m(y_{t+1} = k | H_w, s_t),   k ∈ {Pass, Carry, …, 50/50} (15 classes),

where H_w is the last w event types (w = 1, 2, 5). The model is scored by the strict log loss

  L_m = −(1/N) Σ_i log p_m(y_i | x_i)

over all 690,147 rows, each predicted by the fold model that never saw its match. The loss is in nats: one
nat less loss means the true next event received, on average, e ≈ 2.72 times more probability. A model that
assigns probability exactly 0 to an event that happens gets L = +∞ (strict). The clipped log loss replaces 0 by
machine epsilon and is reported alongside.

## 3. Spatial information and how each family can use it
- Continuous S-GEO / S-VIS (50 columns, experiment 8): actor position, local pressure counts and distances,
  directional lanes and corridors, team shapes (hulls, lines), visible-area descriptors.
- Discrete S-DISC (for count models, which need a finite state): pitch zone (3 × 3), local pressure level
  (0 / 1 / ≥2 / missing), or both (36 states). The cut points are fixed in advance, so they learn nothing from data.
- Compatibility: a model receives a feature only if it can represent it. A Markov chain cannot use 40
  continuous columns, so it is paired with S-DISC (as SMARKOV). An LSTM needs a sequence, so the spatial-only
  cells use the LSTM's fusion head alone (FusionHead). Inapplicable cells are reported as `not_applicable`
  with the reason (`tables/model_feature_compatibility.csv`). They are not hidden.

## 4. The families, briefly
- **FREQ**: class frequencies of the training rows. This is the floor every model must beat.
- **MARKOV**: p(y | H_w) by counting, with back-off to shorter histories. **SMARKOV** is the same with the
  state (H_w, q), where q is a discrete spatial level, backing off first within q and then to the plain chain.
- **NB / HNB**: naive Bayes assumes the inputs are independent given the class. HNB adds the spatial columns
  (histogram or Gaussian likelihoods). It over-counts correlated evidence (40 correlated columns), which makes
  it badly over-confident. The temperature variant HNB-…-T divides the joint log-likelihood by T > 1 (fitted on
  inner folds) to undo this.
- **MLR**: one linear score per class, softmax. **XGB**: boosted trees. **RF**: averaged deep trees. Its raw
  leaf frequencies can be exactly 0, giving +∞ strict log loss, so RF-mix mixes in a little of the class prior
  (λ chosen on out-of-bag rows).
- **MLP**: two hidden layers on [one-hot history; standardised spatial features].
- **LSTM**: reads the w events one by one and combines its final state with φ(s_t) in a small head (late
  fusion). The snapshot belongs to the current event only, so it enters at the end.
- **HMM** (exploratory): 8 hidden "phases of play" emit events (optionally events × zones). The prediction
  filters the last w observations.

## 5. Why "matched protocol" matters
If the spatial model were tuned harder than the history-only model, part of Δ would be tuning, not space.
Here every configuration of a family uses the same candidate, the same stopping rule, seeds derived the same
way and the same inner-CV grids. History-only baselines are re-run under that protocol; historical numbers
from experiments 5–7 are not mixed in.

## 6. Reading Δ and R
Δ_{m,w} = L_m(H_w) − L_m(H_w + S-GEO) is the absolute gain in nats, and R_{m,w} = 100 Δ / L_m(H_w) is the
relative gain in percent. Compare Δ across families with care: a weak history-only model has more room to
improve. That is why the report shows both Δ and the final level L_m(H_w + S-GEO).

## 7. Uncertainty: the match bootstrap
Rows within a match are dependent, so resampling is done over the 304 matches (1000 replicates, seed 7). The
95 % interval is the 2.5–97.5 % percentile of the replicate differences. The 12 registered comparisons
(4 new families × 3 windows) are Holm-adjusted. Everything else is descriptive. The same development matches
were used in experiment 8, so experiment 9 re-analyses them; it does not independently confirm experiment 8.

## 8. Checks you can repeat
- `audit/leakage_audit.py --part history|features|population|neural|xgb`: history windows never cross
  periods. Features are unchanged when the future is removed or altered. Models are unchanged by future
  inputs. Row populations are identical.
- `audit/reference_metrics.py`: independent re-implementation of the metrics and the bootstrap (different seed).
- `tests/test_unified_spatial_experiment9.py`: e.g. HNB equals scikit-learn's CategoricalNB, SMARKOV with one
  spatial level equals the Markov chain, the HMM filter equals brute-force enumeration, OOB indices equal
  scikit-learn's, and the demo CLI refuses final-test matches before reading data.
- `demo_predict.py --match-id <id> --position <n>`: shows one row's history, features and every family's
  out-of-fold probabilities.

## 9. How to read the main tables
- `model_comparison.csv`: one row per cell. Start with `strict_nll`. If it is `inf`, look at `clipped_nll` and
  `n_true_class_zero`.
- `spatial_improvements.csv`: Δ_{m,w}, CI, p, Holm-adjusted p (Holm family rows), relative improvement.
- `comparisons.csv`: every other paired comparison (single groups, S-VIS increment, family vs XGB, SMARKOV
  vs MARKOV, calibration and smoothing effects).
- `tables/coverage_matrix_final_wide.csv`: which cells were trained, re-used, not applicable or failed.

## 10. Questions to test yourself
1. Why can a +∞ strict log loss occur for RF-orig but not for MLR?
2. Why does HNB need temperature scaling when spatial columns are added, but much less with history alone?
3. Why is the snapshot fused after the LSTM rather than fed at every time step?
4. If Δ is large for MLR but small for XGB at H5, which conclusion is safe: "space helps", or "space helps
   more for linear models"? What would you need to separate them?
5. Why is the complete-case analysis a re-analysis of the same predictions rather than a new training run?
