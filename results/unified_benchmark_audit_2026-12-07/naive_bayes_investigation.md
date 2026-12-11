# Naive Bayes investigation

Naive Bayes is a separate model family in this benchmark. It is not part of the Markov,
logistic-regression or tree families.

## 1. Variant chosen

**Categorical Naive Bayes**: each window position is one categorical feature (15 categories for
`e_t`, 16 for each lag including `<START>`). Implementation: `src/unified_benchmark/fast_models.py:118-145`.
It is identical to `sklearn.naive_bayes.CategoricalNB(alpha=α, fit_prior=True, min_categories=V)`
(test `test_categorical_nb_equals_sklearn`, relative tolerance 1e-10).

- *Gaussian NB* does not apply: the inputs are categories, not continuous values.
- *Multinomial / Bernoulli NB* on the one-hot vector add one likelihood factor per one-hot column.
  For one-hot blocks with exactly one active column per position, Bernoulli NB also multiplies in
  the "inactive" columns, and multinomial NB treats all columns as one shared vocabulary. Neither is
  more natural than the categorical model for this data, so neither was run.
- Smoothing: Lidstone `θ_{j,v,k} = (N_{j,v,k} + α)/(N_k + α V_j)`. α is chosen by nested inner CV
  from `{0.01, 0.03, 0.1, 0.3, 1, 3, 10}`. The class prior is the training-row MLE.

## 2. Model and assumption

`P(y=k | x) ∝ π_k ∏_{j=1}^{w} θ_{j,x_j,k}`. The model assumes that the window positions are
conditionally independent given the next event. In football event sequences this assumption is
false. Consecutive events are strongly dependent: for example, `Carry` is very often followed by
`Pass` and preceded by `Ball Receipt`/`Pass`. NB therefore multiplies evidence that overlaps.

## 3. Results (out-of-fold, 690,147 rows)

| Configuration | Strict LL | Brier | Accuracy | Macro-F1 | Shot AP | Mean top confidence | Overconfidence (conf − acc) | Top-label ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NB H1 | 1.158502 | 0.52249 | 0.65047 | 0.1004 | 0.0336 | 0.6505 | −0.00000 | 0.0002 |
| NB H2 | 1.190239 | 0.54697 | 0.59818 | 0.1270 | 0.0379 | 0.6828 | **+0.0846** | 0.0964 |
| NB H5 | 1.281002 | 0.57947 | 0.59032 | 0.1535 | 0.0419 | 0.6933 | **+0.1030** | 0.1095 |
| Markov H1 (reference) | 1.158502 | 0.52249 | 0.65047 | 0.1004 | 0.0336 | 0.6504 | −0.0001 | 0.0002 |
| Markov H5 (reference) | 1.066915 | 0.48938 | 0.66638 | 0.1356 | 0.0739 | 0.6662 | −0.0002 | 0.0018 |

(Source: `model_comparison.csv`, `tables/calibration_summary.csv`. α selected: 0.3 in every fold
for H1 and H2; 0.3 or 1.0 for H5 (`tables/selection/NB_*.csv`). None is on the grid edge.)

## 4. Interpretation

1. **NB H1 ≈ Markov H1.** With one feature, NB is a first-order chain written in Bayes form
   (`mathematical_verification.md` V5). The out-of-fold log losses agree to 6 decimals
   (mean NLL difference 4.6e-9; maximum probability difference 2.8e-4; argmax identical on every
   row — `tables/prediction_identity_checks.csv`). The small difference comes from smoothing
   per class (NB) versus per context (Markov).
2. **Adding history makes NB worse**, whereas every other family improves from H1 to H2. NB H5 is
   0.122 nats worse than NB H1 and 0.229 nats worse than XGBoost H5. The reason is
   over-confidence. Mean top-label confidence rises from 0.650 to 0.693 while accuracy falls from
   0.650 to 0.590. The model's mean predictive entropy (0.96 nats for H5) is far below its realised
   log loss (1.28 nats). This is the expected effect of counting dependent evidence more than once
   (Domingos & Pazzani 1997 explain why NB can still rank or classify reasonably under violated
   independence. Its *probabilities* are what degrade).
3. **NB's decision metrics are not uniformly worse.** NB H5 has the highest macro-F1 among the
   evaluated H5 models (0.154) because its over-confident, extreme posteriors more often make a
   rare class the argmax (Goal Keeper F1 0.22, `per_class_metrics.csv`). This is an example of why
   macro-F1 can reward mis-calibration and is not used for model selection.
4. **Shot reliability** (`figures/fig6_shot_reliability.pdf`): when NB H5 predicts `p(Shot) ≈ 0.5`,
   the observed Shot rate is ≈ 0.16, which is severe over-confidence. The Markov chain, XGBoost and
   the LSTM follow the diagonal closely.

## 5. Conclusion

As a probabilistic next-event model, NB is only competitive on H1, where it is a reparametrised
Markov chain. With longer windows its independence assumption makes the probabilities
over-confident and the log loss worse. It is a useful reference for the value of modelling
interactions between window positions. It should not be a candidate for the final model.
Recalibration, for example temperature scaling fitted in inner CV, would reduce the
over-confidence. It was not applied, because no family is recalibrated in this benchmark.
