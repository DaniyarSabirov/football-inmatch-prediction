# Feature definitions and standardized naming

Task: `actions15_360current_v1` (all numbers in this file). Verified facts are marked
**[verified]** with the script/table that establishes them; inferences are marked **[inference]**.

## 1. Notation

For one (match, period) sequence of canonical `actions15` observations ordered by StatsBomb
`index`, let `e_t ∈ {0,…,14}` be the class of the *current* observation (position `seq_pos = t`)
and `e_{t+1}` the class of the *next canonical observation* (the target). `K = 15`.
`<START>` (id 15, `event_history.PAD`, `src/sequence_models/event_history.py:39`) fills positions
before the start of the sequence.

A feature configuration `H<w>` is the **window of the w most recent canonical events up to and
including the current one**:

```
H<w>:  x_t = (e_{t-w+1}, …, e_{t-1}, e_t)
H1:    x_t = (e_t)
H2:    x_t = (e_{t-1}, e_t)
H5:    x_t = (e_{t-4}, e_{t-3}, e_{t-2}, e_{t-1}, e_t)
```

Convention **A** (the window *includes* the current event) is used everywhere, because every
historical model already used it: `history_ids(table, n_previous)` returns columns
`E_{t-n_previous}, …, E_t` (`event_history.py:54-79`), with `n_previous = w − 1`. **[verified]**
— the stored XGB-F0 / XGB-H2 / XGB-H5 / MLR-H5 / MLP-H5 / LSTM-H5 / RF-H5 models re-predict
their stored out-of-fold probabilities bit-identically from windows taken from the registry
(`tables/feature_equivalence_verification.csv`, 18/18 checks).

Only event **types** enter. No time, location, team, player, outcome, 360 freeze-frame or
target-derived information is used by any model in this benchmark. Earlier events in the window
are *canonical observations*, which may lack a 360 snapshot themselves (only the current event
needs one, Protocol B); a row is never dropped because an earlier window position lacks 360.

### Why "F0" was renamed

Historical labels mixed two axes: "F0" in `XGB-F0` / `logistic_F0` meant *feature set 0 =
current event type only*, i.e. one observed event, while "H2"/"H5" counted observed events.
Writing F0 as "H0" would wrongly suggest zero observed events. The standardized name is therefore
**H1**. The empirical frequency model uses no event at all and is labelled `FREQ|-` (never F0/H0).

## 2. Feature configurations

| Name | Window `w` | Observed events | `n_previous` | One-hot width | Windows the encoding admits |
|---|---|---|---|---|---|
| — (`FREQ`) | 0 | none | — | 0 | 1 |
| H1 | 1 | `e_t` | 0 | 15 | 15 |
| H2 | 2 | `e_{t-1}, e_t` | 1 | 15 + 16 = 31 | 16·15 = 240 |
| H5 | 5 | `e_{t-4} … e_t` | 4 | 15 + 4·16 = 79 | 16⁴·15 = 983,040 |

The one-hot width is `15 + 16·(w−1)`: the current event has 15 categories (never `<START>`,
enforced at `event_history.py:86-87`), each lag 16. Registry:
`src/unified_benchmark/registry.py` (`FeatureConfig.one_hot_width`).

All three windows are *sub-windows of one stored H5 context* (`rows.ctx`, columns
`e_{t-4} … e_t`). `Inputs.ids("H<w>")` returns `ctx[:, 5-w:]`
(`src/unified_benchmark/data.py:47-50`). Consequently **every configuration of every family
uses exactly the same 690,147 rows, the same folds and the same targets**; only the number of
visible past events differs.

## 3. Representation per model family (information equivalence)

| Family | Representation of `H<w>` | Code |
|---|---|---|
| Empirical Frequency | none (prior only) | `fast_models.Frequency` |
| Markov Chain | integer tuple; contexts = suffixes of the window | `fast_models.MarkovBackoff` |
| Naive Bayes | `w` categorical features (15 / 16 categories) | `fast_models.CategoricalNB` |
| Multinomial LR | one-hot blocks (`event_history.encode`) | `fast_models.MLR` |
| XGBoost | the same one-hot blocks | `xgboost_experiment` (exp. 5/5B, re-used) |
| MLP | the same one-hot blocks, as embedding-bag column indices | `trainers.MLPw`, `trainers.column_indices` |
| LSTM | sequence of `w` one-hot vectors (16 symbols), oldest first | `lstm_h5_experiment.LSTMH5` (unchanged) |
| Random Forest | the same one-hot blocks | `random_forest_h5_experiment.make_forest` (unchanged) |

These representations are bijective functions of the same integer window, so the *information*
is identical; what differs is the *hypothesis class*:

- One-hot + linear (MLR) is **additive across positions**: `z_k = b_k + Σ_j w_{k, j, x_j}`. It
  cannot represent interactions between positions (e.g. "Pass after Pressure" differently from
  the sum of the "Pass now" and "Pressure before" effects). With H1 there is only one position,
  so MLR is saturated (one free logit per (e_t, class) up to the softmax gauge) and can represent
  any first-order transition table.
- The Markov chain is the **fully interacting** model: one probability vector per observed
  context, with back-off when the context is rare.
- Naive Bayes assumes **conditional independence of positions given the next event** — a
  different (generative) restriction from MLR's additive logits.
- XGBoost, MLP, LSTM and RF can learn interactions.

## 4. Model × feature matrix

| Family | — | H1 | H2 | H5 |
|---|---|---|---|---|
| FREQ | unified refit | — | — | — |
| MARKOV | — | unified refit | unified refit (+ historical-rule refit) | unified (new, order 4) |
| MLR | — | unified refit | unified (new) | unified refit |
| XGB | — | exp. 5 (`XGB-F0`) | exp. 5B | exp. 5 |
| MLP | — | unified (new) | unified (new) | exp. 6B |
| LSTM | — | unified (new) | unified (new) | exp. 6C |
| RF | — | unified (new) | unified (new) | exp. 7 |
| NB | — | unified (new) | unified (new) | unified (new) |

"exp. N" = the historical out-of-fold predictions are re-used after verification by bit-identical
re-prediction; "unified" = trained in this benchmark under the shared protocol
(`experiment_matrix.csv` lists every cell with its source and status).

## 5. Leakage audit of the features [verified]

- Windows are built from the canonical observation table in StatsBomb `index` order within one
  (match, period) sequence (`history_ids` checks contiguity and `seq_pos`, lines 65-70); lags
  never cross a period or match boundary (`pos >= lag`, line 77).
- The target `e_{t+1}` never enters a window of row `t`: the window ends at `e_t`
  (`dataset_reconciliation.md`, check "target = next observation").
- No feature uses outcome, end location, recipient, `related_events`, duration, possession ids,
  or the 360 frame. The 360 snapshot is used only to decide row *eligibility*.
- Padding is `<START>` (a sequence-start symbol), not "unknown": the model learns that the
  event is among the first of the period. This is information available at observation time.

## 6. Old-to-new names

See `feature_naming_mapping.csv` (22 rows: 11 historical labels + 11 new combinations).
