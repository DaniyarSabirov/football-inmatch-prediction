# Study guide — unified next-event benchmark

For preparing the supervisor discussion. Each topic has: **intuition**, **mathematics**, **where it
is in the code**, and **likely questions with answers**. Numbers are on the canonical task
`actions15_360current_v1` (690,147 rows, 304 development matches, out-of-fold). The final-test
matches were never used.

---

## 0. Try it yourself (demo CLI, read-only)

```bash
# list development matches with their fold
.venv/bin/python scripts/unified_benchmark/demo_prediction.py --list-matches | head
# list the first 20 rows of a match/period
.venv/bin/python scripts/unified_benchmark/demo_prediction.py --match <id> --period 1 --list-rows 20
# show every model's prediction for one row
.venv/bin/python scripts/unified_benchmark/demo_prediction.py --match <id> --period 1 --seq-pos <t>
# a random row whose true next event is a Shot
.venv/bin/python scripts/unified_benchmark/demo_prediction.py --random-shot
```

The demo prints the H5 window, the actual next event, and for every model `p(true)`,
`−log p(true)` (that row's contribution to the log loss), the row's Brier score, the argmax and
the top-3 classes. It refuses any match not in the development manifest. A worked example is in
§9.

---

## 1. The task in one sentence

Given the type of the current on-ball event (and optionally the 1 or 4 events before it),
output a probability for each of the 15 possible types of the **next canonical event**.

- *Canonical*: companion records (K1–K3) are removed, `Ball Receipt*` is not in the
  vocabulary, so the "next event" may skip raw records (41 % of rows skip at least one).
- *Row*: the current event must have a usable 360 snapshot (Protocol B); the target need not.
- *Order*: StatsBomb `index`, never timestamps (46,091 transitions have equal timestamps).

**Q: Why 690,147 and not 701,144 rows?** 701,144 is the old scenarioD15 task (no companion
removal). Removing companions deletes 10,916 rows whose current event is a companion (K2 9,397,
K1 973, K3 546) and 81 rows whose only successor was a companion. Total 10,997.
See `dataset_reconciliation.md`.

**Q: And 799,951 / 799,309?** Observations (events) and transitions (event pairs) of
scenarioD15 — not evaluation rows.

---

## 2. Features: H1, H2, H5

**Intuition.** H<w> = "how many recent events does the model see, counting the current one".

**Maths.** `x_t = (e_{t−w+1}, …, e_t)`; positions before the start of the period are `<START>`.
H1 = `(e_t)`, H2 = `(e_{t−1}, e_t)`, H5 = `(e_{t−4}, …, e_t)`. One-hot widths 15 / 31 / 79.

**Code.** `src/sequence_models/event_history.py:54-79` (`history_ids`), one-hot at lines 82-99;
registry `src/unified_benchmark/registry.py`; windows of all three configurations are slices of
one stored array (`src/unified_benchmark/data.py:47-50`).

**Q: What was "F0"?** "Feature set 0" = current event only = **H1** in the new naming. It never
meant "no event". The frequency model, which sees nothing, is `FREQ|-`.

**Q: Do all models really see the same information?** Yes: same rows, same folds, same windows.
Verified by re-predicting every stored historical model bit-identically from the registry windows
(`tables/feature_equivalence_verification.csv`, 18/18).

---

## 3. The models (one line of intuition each)

| Family | Intuition | Key formula |
|---|---|---|
| Frequency | "always predict the overall class shares" | `p_k = (N_k+1)/(N+15)` |
| Markov chain | "look up what followed this exact context in training" | `p(k|ctx) = (C(ctx,k)+α)/(C(ctx)+15α)` |
| Naive Bayes | "each past event votes independently" | `p(k|x) ∝ π_k ∏_j θ_{j,x_j,k}` |
| MLR | "add up a score per (position, event, class), softmax" | `p = softmax(W φ(x) + b)` |
| XGBoost | "many small trees correct each other's logit errors" | `z = Σ_m f_m(x)`, softmax |
| MLP | "learned non-linear combination of the one-hot inputs" | `z = W_2 ReLU(W_1 φ + b_1) + b_2` |
| LSTM | "read the events in order, keep a memory" | gates `i,f,o,g`, `z = W h_w + b` |
| Random forest | "average the class shares of the leaves the row falls into" | `p = (1/T) Σ_t leaf frequencies` |

Details and code lines: `model_definitions.md`.

**Q: Why is MLR on H5 worse than the Markov chain on H2?** MLR is *additive* over positions: the
logit of "Shot" is `b + w(e_t) + w(e_{t−1}) + …`; it cannot express that "Pass after Carry" means
something different from "Pass" plus "Carry-before". The Markov chain conditions on the whole
context jointly. With H1 there is only one position, so both are equally expressive.

**Q: Is logistic regression with H1 the same as a first-order Markov chain?** In the limit
(no regularisation, no smoothing) both estimate `C(a,k)/C(a)` exactly; with regularisation /
smoothing they differ slightly. See §5 and `logistic_regression_investigation.md`.

**Q: Binary or multinomial logistic regression?** Multinomial (softmax over 15 classes, one
coefficient row per class). scikit-learn 1.9 uses the multinomial loss for ≥ 3 classes with every
solver except liblinear. A one-vs-rest model would fit 15 separate sigmoid models whose outputs
do not sum to 1.

---

## 4. Log loss, likelihood and the infinite value

**Intuition.** For each row, look at the probability the model gave to what actually happened;
take −log; average. Confident and right → near 0. Confident and wrong → large. Probability 0 for
what happened → **infinite**.

**Maths.** `L = −(1/N) Σ_i ln p(y_i|x_i)` (nats). Same thing as cross-entropy with one-hot
targets and as the mean negative log-likelihood. Total log-likelihood `ℓ = −N·L`.
Uniform guess: `ln 15 = 2.708`. Frequency model: 1.596.

**Code.** `src/unified_benchmark/evaluation.py:69-75` (strict and clipped per-row NLL).

**Q: Why is RF-H5's log loss infinite? Isn't that a bug?** No. A random forest's probability is
the average of leaf class frequencies. If none of the 200 trees has a training example of class
`k` in the leaf the row reaches, `p_k = 0` exactly. In fold 2, two rows had their true class at
probability 0 (a Shot after `<START>×4, Pass`, and a Dribble after
`Duel, Clearance, Pass, Pass, Pass`). One such row makes the mean infinite. That is the correct
value of the metric. See `random_forest_zero_probability_audit.md`.

**Q: Then why does sklearn give a finite number?** `sklearn.metrics.log_loss` clips probabilities
to `[ε, 1−ε]` with ε = 2.2e-16, so a zero contributes −ln ε ≈ 36. That number depends on the
arbitrary ε. We report it only as a labelled sensitivity value.

**Q: How do you fix it properly?** By changing the *model* so it never outputs 0 (e.g. mixing
with the uniform or prior distribution, or adding pseudo-counts in every leaf), with the amount of
smoothing chosen by inner cross-validation, never on the evaluation fold.

**Q: Did smoothing make RF competitive?** Not by itself. Smoothing the forest that was *already
selected* only removed the +∞ (1.07183, still 0.020 behind XGBoost). The real problem was
upstream. The forest had been selected by *strict* inner log loss, which gives +∞ to every
candidate with a single zero. That rules out all deep forests. When a tiny smoothing
(λ = 10⁻⁶, fixed in advance) is applied to *every* candidate before selecting, the inner CV picks a
deeper forest. RF H5 then reaches 1.05268, level with MLP H5 and 0.0008 behind XGBoost. Lesson:
for a model that can output exact zeros, fix the smoothing rule *before* model selection
(`random_forest_zero_probability_audit.md` §7).

---

## 5. Other metrics

- **Brier score** (unscaled, range [0, 2]): `(1/N) Σ_i Σ_k (p_ik − 1[y_i=k])²`. Uniform = 0.933.
- **Accuracy** and **macro-F1** use the argmax; with 73 % Pass+Carry they mostly measure whether
  the model predicts rare classes at all, not probability quality.
- **Shot AP**: ranking quality of `p(Shot)`; random = prevalence = 0.0105.

**Q: How can accuracy be 0.67 while macro-F1 is only 0.13?** Accuracy counts correct rows;
Pass and Carry make up 73 % of them and the models predict them well (F1 ≈ 0.75–0.80). Macro-F1
averages F1 over all 15 classes *equally*. Most rare classes are never the argmax (their
probability is rarely the largest), so their F1 is 0 and pulls the average down. Both numbers are
correct; they answer different questions.

**Q: Why can a better Shot AP come with a worse accuracy?** Shot AP only asks whether rows that
precede a shot get a *higher p(Shot) than other rows* (ranking), whatever the argmax is. A Shot is
almost never the argmax (p(Shot) rarely exceeds p(Pass)), so improving the Shot ranking barely
changes accuracy. Example: LSTM H5 has the best Shot AP (0.081) but the same accuracy as XGB H5
(0.6669 vs 0.6668).

**Q: Why does Naive Bayes have the highest macro-F1 (0.154 on H5) but the worst log loss?** NB
multiplies the five lag likelihoods as if they were independent. They are not, so it double-counts
evidence and becomes overconfident (mean top confidence 0.693 vs accuracy 0.590). The
overconfidence pushes rare classes to the argmax more often (higher macro-F1) at the price of many
confident errors (log loss 1.281).

**Q: Which metric decides?** The strict log loss (proper scoring rule, matches the training
objective, used for hyperparameter selection). Others are secondary.

---

## 6. Protocol and statistics

- 5 match-grouped outer folds (experiment 2); every row predicted once by a model that never saw
  its match.
- Hyperparameters: leave-one-inner-fold-out over the 4 training folds; the outer fold is used
  once, for evaluation.
- Uncertainty: match-level bootstrap (1,000 resamples of the 304 matches), **paired** — both
  models evaluated on the same resampled matches.

**Q: Why resample matches, not rows?** Rows within a match are dependent (same teams, same game
state). Resampling rows would understate the uncertainty.

**Q: Is a difference of 0.001 nats meaningful?** Statistically, if the paired bootstrap interval
excludes 0. Practically: `exp(0.001) ≈ 1.001`, i.e. the better model gives the observed events on
average 0.1 % higher probability — negligible for most uses.

---

## 7. Results (what you should remember)

Strict out-of-fold log loss in nats (lower is better); 690,147 rows; full table in
`model_comparison.csv`.

| Family | H1 | H2 | H5 |
|---|---:|---:|---:|
| Frequency (no history) | 1.5962 | | |
| Markov chain | 1.1585 | 1.0678 | 1.0669 |
| Multinomial LR (additive) | 1.1585 | 1.1127 | 1.1030 |
| XGBoost | 1.1585 | 1.0676 | 1.0518 |
| MLP | 1.1590 | 1.0690 | 1.0527 |
| LSTM | 1.1592 | 1.0688 | **1.0515** |
| Random forest (primary) | 1.1805 | 1.0755 | **+∞** (2 zero rows) |
| Random forest, re-selected (diagnostic) | 1.1586 | 1.0681 | 1.0527 |
| Naive Bayes | 1.1585 | 1.1902 | 1.2810 |

Five things to be able to explain:

1. **History matters, mostly the previous event.** H1→H2 improves every flexible model by about
   0.09 nats; H2→H5 by a further 0.016–0.017 (XGB/MLP/LSTM) and by 0.001 for the Markov chain (data
   sparsity: order-4 contexts are rare).
2. **On H1 all reasonable models are the same model.** With one categorical input, a saturated
   model can only learn the 15×15 transition table. Markov, MLR, XGB and NB agree to 3×10⁻⁶ nats.
   MLP/LSTM are 0.0005–0.0007 worse, plausibly because they train on 90 % of the outer-training matches (10 % are held back for early stopping) and do not reach the exact table (inference, not tested separately).
3. **MLR on H2/H5 is worse than the Markov chain** because it is *additive* in the lags: it cannot
   represent "Pass after Duel" differently from "Pass after Pass" beyond adding two effects. Trees,
   MLP and LSTM learn interactions.
4. **The top three on H5 (LSTM, XGB, MLP) are within 0.0012 nats.** LSTM vs XGB is −0.00038
   (95 % CI −0.00069 to −0.00009): statistically detectable, practically negligible (0.04 % higher
   probability for the observed event on average).
5. **Naive Bayes gets worse with more history** (1.159 → 1.190 → 1.281) because its independence
   assumption is violated more strongly with more lags.

## 8. How do we know the numbers are right? (verification)

- **Evaluator**: hand-computed examples, an independent pure-Python implementation and
  scikit-learn agree (`tests/test_unified_benchmark_evaluation.py`, 15 tests).
- **Historical reproduction**: all 77 historically reported values (11 models × 7 metrics) were
  recomputed from the stored predictions and match the reported rounding (77/77).
- **Same inputs for every model**: every stored historical model re-predicts bit-identically from
  the new window registry (18/18). Every prediction file is checked against the canonical
  manifest (row ids, order, fold, rows sum to 1).
- **MLR is multinomial**: the gradient of an independent numpy implementation of the softmax
  objective at the solver output is ≈ 10⁻¹² (`logistic_regression_investigation.md`).
- **Second independent audit**: `scripts/unified_benchmark/independent_audit.py` recomputes every
  primary metric with sklearn/numpy and checks folds, windows, final-test absence and file
  integrity (`audit/independent_audit.csv`).
- **No leakage**: outer folds are match-grouped; tuning uses inner folds only; the 83 final-test
  matches are absent from the manifest (checked by id).

## 9. Worked example (output of the demo, `study_guide/demo_example_output.txt`)

```
Match 3802709  period 2  outer fold 1 (out-of-fold development prediction, not final test)
  Ligue 1 2021/2022, 2022-02-26: Paris Saint-Germain 3–1 Saint-Étienne
Current event e_t : Carry  (event id 9514497f-e1e6-4797-a407-091b4cdc5b51, StatsBomb index 3172, seq_pos 927)
Window H5 (e_t-4 .. e_t): ['Pass', 'Carry', 'Pass', 'Pass', 'Carry']
  H2 uses ['Pass', 'Carry'], H1 uses ['Carry']
Actual next event e_t+1: Shot  (raw records skipped in between: 0)

   config  p(true)  -log p(true)  Brier argmax  p(Shot)                                        top-3
   FREQ|-   0.0105        4.5573 1.2667   Pass   0.0105      Pass 0.401, Carry 0.329, Pressure 0.126
MARKOV|H1   0.0093        4.6746 1.5522   Pass   0.0093 Pass 0.725, Pressure 0.211, Miscontrol 0.019
MARKOV|H2   0.0075        4.8936 1.6180   Pass   0.0075 Pass 0.771, Pressure 0.197, Miscontrol 0.015
MARKOV|H5   0.0047        5.3504 1.6261   Pass   0.0047 Pass 0.773, Pressure 0.194, Miscontrol 0.019
   MLR|H1   0.0093        4.6749 1.5522   Pass   0.0093 Pass 0.725, Pressure 0.211, Miscontrol 0.019
   MLR|H2   0.0079        4.8393 1.6090   Pass   0.0079 Pass 0.765, Pressure 0.199, Miscontrol 0.017
   MLR|H5   0.0050        5.2889 1.6192   Pass   0.0050 Pass 0.767, Pressure 0.203, Miscontrol 0.018
   XGB|H1   0.0093        4.6749 1.5523   Pass   0.0093 Pass 0.725, Pressure 0.211, Miscontrol 0.019
   XGB|H2   0.0074        4.9005 1.6181   Pass   0.0074 Pass 0.771, Pressure 0.197, Miscontrol 0.015
   XGB|H5   0.0053        5.2491 1.6135   Pass   0.0053 Pass 0.763, Pressure 0.203, Miscontrol 0.019
   MLP|H1   0.0088        4.7289 1.5629   Pass   0.0088 Pass 0.733, Pressure 0.205, Miscontrol 0.018
   MLP|H2   0.0073        4.9245 1.6294   Pass   0.0073 Pass 0.780, Pressure 0.188, Miscontrol 0.016
   MLP|H5   0.0046        5.3905 1.6107   Pass   0.0046 Pass 0.758, Pressure 0.211, Miscontrol 0.019
  LSTM|H1   0.0088        4.7352 1.5644   Pass   0.0088 Pass 0.735, Pressure 0.204, Miscontrol 0.017
  LSTM|H2   0.0084        4.7833 1.6137   Pass   0.0084 Pass 0.769, Pressure 0.195, Miscontrol 0.018
  LSTM|H5   0.0052        5.2652 1.6247   Pass   0.0052 Pass 0.772, Pressure 0.199, Miscontrol 0.016
    RF|H1   0.0097        4.6356 1.5270   Pass   0.0097 Pass 0.709, Pressure 0.205, Miscontrol 0.019
    RF|H2   0.0075        4.8867 1.6094   Pass   0.0075 Pass 0.765, Pressure 0.196, Miscontrol 0.015
    RF|H5   0.0055        5.2053 1.5818   Pass   0.0055 Pass 0.744, Pressure 0.198, Miscontrol 0.021
    NB|H1   0.0093        4.6753 1.5523   Pass   0.0093 Pass 0.725, Pressure 0.211, Miscontrol 0.019
    NB|H2   0.0062        5.0816 1.6329   Pass   0.0062 Pass 0.780, Pressure 0.190, Miscontrol 0.017
    NB|H5   0.0064        5.0508 1.5762   Pass   0.0064 Pass 0.737, Pressure 0.212, Miscontrol 0.030
```

How to read it, line by line:

- **The situation.** In PSG–Saint-Étienne (Ligue 1 2021/22, second half), the history is
  Pass, Carry, Pass, Pass, Carry. The current event is a Carry. The next event was a **Shot**.
- **Probability of the truth.** Every model gives the Shot a small probability, about 0.005–0.010,
  because shots are rare after carries. The per-row log loss is therefore large, −ln 0.005 ≈ 5.3.
  This is normal. Log loss is an *average*, and a good model is one that gives high probability
  to what happens *most of the time*.
- **More history can be worse on one row.** The H5 models give *less* probability to the shot
  here than the H1 models. In the training data, shots follow this five-event sequence less often
  than they follow a Carry in general. On average H5 is much better (−0.09 to −0.11 nats for
  Markov, XGB, MLP and LSTM), but not on every row.
- **Brier.** For one row this is `Σ_k (p_k − 1[k = Shot])²`. Because p(Pass) ≈ 0.75 and the
  truth is Shot, the score is about 1.6 out of a maximum of 2.
- **Argmax.** It is "Pass" for every model. Accuracy counts this row as wrong for every model, so
  accuracy cannot distinguish the models here. Log loss can.

Try your own: `--list-matches`, then `--match <id> --list-rows 30`, then
`--match <id> --period <p> --seq-pos <n>`. Final-test matches are refused.
