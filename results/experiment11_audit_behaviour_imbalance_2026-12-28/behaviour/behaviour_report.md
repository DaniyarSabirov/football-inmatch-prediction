# Main Task A — actual model behaviour (all 15 classes)

Experiment 11, 2026-12-28. Development out-of-fold predictions only.

**Sources.** All 410 verified OOF cells were scored with an independent metric implementation
(`src/experiment11/metrics.py`, test-verified against hand calculations and scikit-learn). Scripts:
- `scripts/experiment11/behaviour_analysis.py`
- `observation_examples.py`
- `posthoc_decisions.py`

**Data files.** All in this directory:

| File | Contents |
|---|---|
| `all_cells_metrics.csv` | one row per cell: proper scores, decision metrics, calibration, confidence profile |
| `all_cells_per_class.csv` | cell × class: support, argmax and mean-probability frequencies, P/R/F1, AP, per-class NLL, both Brier decompositions, classwise ECE, rank of the true class |
| `focus_confusion.csv` | absolute, row-normalised and column-normalised confusion matrices for 33 focus cells |
| `empirical_transitions.csv` | 15 × 15 transition counts and probabilities |
| `focus_transition_probabilities.csv` | model-implied vs empirical P(next \| current) |
| `focus_performance_by_current.csv` | performance by current event |
| `focus_transition_pair_groups.csv` | performance by transition-pair frequency group |
| `baselines.csv` | majority, persistence (deterministic and probabilistic) |
| `observation_examples.md` / `.csv` | deterministic observation-level examples |
| `posthoc_*.csv` | decision rules and calibration (Hypothesis 6) |

**Conventions.**
- Class ids 0–14 are 0-based (c = id + 1).
- Strict NLL is in mean nats per row.
- Decision metrics use argmax unless stated otherwise.
- ECE uses 15 equal-width bins, right-closed.

## 1. Three different distributions (§7.1)

For every cell, three quantities are reported per class:
- the **actual** target frequency;
- the **argmax label** frequency;
- the **mean predicted probability**.

Their relationship decides between "probability bias" and "decision-rule effect".

| XGB (θ_A) | H1 | H5 | H5+S | H5+S+T |
|---|---|---|---|---|
| Pass: actual / argmax / mean p | .402 / .549 / .402 | .402 / .486 / .402 | .402 / .450 / .402 | .402 / .451 / .402 |
| Carry: actual / argmax / mean p | .330 / .451 / .330 | .330 / .489 / .330 | .330 / .463 / .330 | .330 / .460 / .330 |
| Pressure: actual / argmax / mean p | .124 / 0 / .124 | .124 / .007 / .124 | .124 / .034 / .124 | .124 / .034 / .124 |
| argmax share of Pass + Carry (actual 0.732) | 1.000 | 0.975 | 0.913 | 0.911 |
| classes never predicted | 13 | 6 | 1 | 0 |

**Mean probability is close to the actual frequency** (`meanprob_over_actual`):
- **XGB and MLR:** within ±0.4 % relative for every class at H1 and H5. At H5+S+T, the extremes are
  Goal Keeper 0.986 and 50/50 0.957 (XGB) and Duel 1.002 (MLR).
- **MLP and LSTM at H5+S+T:** individual minority classes deviate by up to ±6.6 % relative (MLP: Shot 1.066,
  Block 0.969; LSTM: Shot 0.937, 50/50 0.901).
- **MARKOV|H5:** rare classes are slightly over-weighted (1.01–1.08), plus 50/50 at 1.54. This is consistent
  with Lidstone smoothing toward uniform.

These deviations are small against the argmax distortions (×0–×1.48). For the classes that drive the labels
(Pass, Carry, Pressure) the ratio is 0.989–1.001 in every one of these cells. The probabilities therefore have
**no systematic frequent-class bias** (calibration-in-the-large holds approximately).

**The argmax labels are not frequency-matched.** Pass is over-predicted by ×1.12–1.37 and Carry by ×1.37–1.48.
All other classes are under-predicted. Under H5+S+T, the ratio is 0.71 for Ball Recovery, 0.64 for Clearance,
0.53 for Shot, 0.28 for Pressure, below 0.06 for Dribble, Miscontrol, Dispossessed and Interception, and about
0 for Foul Committed and 50/50.

**NB is the exception.** Its mean probabilities are biased: Pass ×0.95, Carry ×1.08, Dispossessed ×1.28,
50/50 ×1.33. This is consistent with its conditional-independence misspecification (§5 of
`hypotheses/root_cause_assessment.md`).

**Conclusion.** The overprediction of Pass and Carry, and the underprediction of the other 13 classes, are
**consistent with the argmax rule applied to close-to-calibrated probabilities**, not with biased mean probabilities. This does
not imply that the probabilities are good for minority classes. Their *discrimination* is limited (§2).

## 2. Per-class performance (§7.2) — XGB as the representative strong model

| Class (support) | Recall: H1 → H5 → H5+S+T | Precision: H5+S+T | AP: H1 → H5 → H5+S → H5+S+T | NLL \| true: H1 → H5+S+T |
|---|---|---|---|---|
| Pass (277,340) | .866 → .823 → .803 | .716 | .689 → .754 → .838 → .840 | 0.655 → 0.578 |
| Carry (227,728) | .916 → .989 → .973 | .698 | .699 → .778 → .847 → .852 | 0.501 → 0.361 |
| Pressure (85,509) | 0 → .021 → .129 | .468 | .191 → .256 → .341 → .344 | 1.934 → 1.687 |
| Ball Recovery (26,560) | 0 → .146 → .283 | .398 | .197 → .289 → .321 → .325 | 2.405 → 1.930 |
| Block (10,585) | 0 → .044 → .153 | .405 | .097 → .141 → .209 → .238 | 3.353 → 2.591 |
| Clearance (10,294) | 0 → .047 → .327 | .515 | .100 → .157 → .443 → .446 | 3.349 → 2.187 |
| Dribble (8,216) | 0 → 0 → .013 | .290 | .045 → .115 → .153 → .154 | 3.463 → 2.616 |
| Miscontrol (7,247) | 0 → 0 → .021 | .386 | .019 → .048 → .105 → .111 | 4.182 → 3.428 |
| Shot (7,212) | 0 → .003 → .293 | .555 | .034 → .077 → .422 → .423 | 4.191 → 2.103 |
| Duel (6,851) | 0 → 0 → .152 | .379 | .025 → .076 → .196 → .219 | 3.872 → 2.822 |
| Foul Committed (6,407) | 0 → 0 → .001 | .280 | .025 → .060 → .079 → .080 | 4.241 → 3.501 |
| Dispossessed (6,280) | 0 → 0 → .007 | .301 | .038 → .103 → .129 → .130 | 3.655 → 2.644 |
| Interception (6,210) | 0 → 0 → .009 | .383 | .019 → .025 → .057 → .061 | 4.115 → 3.674 |
| Goal Keeper (3,149) | 0 → .017 → .071 | .321 | .134 → .161 → .217 → .217 | 3.367 → 2.746 |
| 50/50 (559) | 0 → 0 → 0 | 0 (1 prediction, wrong) | .012 → .013 → .014 → .015 | 5.158 → 5.188 |

Prevalence (the AP of a random scorer) is 0.0008–0.124 for the minority classes.

**Frequency groups** (defined transparently by support):
- **frequent:** Pass, Carry (> 30 % each);
- **intermediate:** Pressure, Ball Recovery (3.8–12.4 %);
- **infrequent:** the 11 classes with 0.08–1.5 %.

**Minority-class quality improves with information.**
- **Every** minority class except 50/50 improves in AP and per-class NLL from H1 to H5+S+T. For 50/50 the AP rises
  slightly (+0.0029 [+0.0011, +0.0060]) and the NLL does not improve (+0.030 [−0.063, +0.125]).
- The largest gains come from S-GEO: Shot AP ×5.5 and Clearance ×2.8 from H5 to H5+S.
- T adds little to every class: Block +0.029 AP, Duel +0.023, all others ≤ 0.006.
- 50/50 is ranked far above chance (XGB|H5+S+T: AUC 0.953, AP 18 × prevalence; H1 already gives 0.939 and 15 ×), but
  its absolute AP (0.015) is too low for useful decisions, and S and T add little (Hypothesis 4; errata X6).

**Global metrics, focus cells** (complete list: `all_cells_metrics.csv`):

| Cell | Strict NLL | Brier | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Macro AP | ECE (top) | Mean classwise ECE |
|---|---|---|---|---|---|---|---|---|---|
| FREQ | 1.5962 | 0.7116 | 0.4019 | 0.0382 | 0.2304 | 0.0667 | 0.0662 | 0.0000 | 0.0000 |
| MARKOV\|H1 | 1.1585 | 0.5225 | 0.6505 | 0.1004 | 0.5497 | 0.1188 | 0.1548 | 0.0002 | 0.0000 |
| MARKOV\|H5 | 1.0669 | 0.4894 | 0.6664 | 0.1356 | 0.5797 | 0.1412 | 0.2008 | 0.0018 | 0.0010 |
| NB\|H5 | 1.2810 | 0.5795 | 0.5903 | 0.1535 | 0.5264 | 0.1524 | 0.1717 | 0.1095 | 0.0169 |
| MLR\|H5 | 1.1030 | 0.5057 | 0.6491 | 0.1219 | 0.5579 | 0.1308 | 0.1906 | 0.0309 | 0.0063 |
| MLR\|H5+S+T | 1.0240 | 0.4750 | 0.6603 | 0.1791 | 0.5886 | 0.1679 | 0.2464 | 0.0091 | 0.0042 |
| XGB\|H5 | 1.0523 | 0.4880 | 0.6667 | 0.1330 | 0.5781 | 0.1393 | 0.2035 | 0.0017 | 0.0004 |
| XGB\|H5+S+T | 0.9306 | 0.4411 | 0.6835 | 0.2361 | 0.6274 | 0.2158 | 0.2969 | 0.0056 | 0.0010 |
| MLP\|H5+S+T | 0.9319 | 0.4427 | 0.6822 | 0.2232 | 0.6247 | 0.2079 | 0.2915 | 0.0036 | 0.0009 |
| LSTM\|H5+S+T | 0.9389 | 0.4452 | 0.6805 | 0.2172 | 0.6214 | 0.2012 | 0.2870 | 0.0048 | 0.0007 |

**Two Brier decompositions** (both in `all_cells_per_class.csv`):
- **Output-class component** `brier_output_component`: B_c = mean_i (p_ic − 1[y_i = c])², summing to the
  Brier score. It is dominated by the frequent columns: Pass 0.137 and Carry 0.090 for XGB|H5+S+T.
- **Target-conditional score** `brier_given_true`: the error of the whole vector on rows whose actual class is c.
  It is largest for the rare classes, 1.27–1.35 for Miscontrol, Interception, Foul Committed and 50/50, against
  0.14 for Carry.

The first decomposition says *which output column contributes error*. The second says *which actual events are
predicted badly*. They must not be read interchangeably.

## 3. Confusion patterns (§7.2)

XGB|H5+S+T has 218,458 errors. Their composition:

| Group of errors | Share of all errors |
|---|---|
| predicted Pass or Carry | 84.4 % |
| actual class Pass or Carry | 27.8 % |
| Pressure → Pass | 21.1 % |
| Pass → Carry | 17.4 % |
| Pressure → Carry | 11.3 % |
| Ball Recovery → Carry | 4.6 % |
| Pass → Pressure | 3.8 % |
| Ball Recovery → Pass | 3.5 % |
| Dribble → Pass | 3.4 % |
| Dispossessed → Pass | 2.6 % |
| Block → Carry | 2.6 % |
| Interception → Carry | 2.5 % |

(Arrows read actual → predicted.)

- **The three largest confusions are 50 % of all errors.** Each is the uncertainty of "who acts next after an
  on-ball action": the team's next action (Pass / Carry), or an opponent's Pressure.
- **Row-normalised:** Dribble (89 %) and Dispossessed (91 %) are mostly predicted as Pass. Interception (89 %)
  is mostly predicted as Carry. Shot is predicted as Shot in 29 % of its rows, as Pass in 33 % and as Carry
  in 23 %.
- **Column-normalised (precision view):** when the model does predict a minority class it is right 29–56 % of
  the time, for example Shot 56 %, Clearance 52 % and Pressure 47 %.
- **Never or rarely predicted** under H5+S+T (argmax share < 0.1 %):
  - Foul Committed: 25 predictions in 690,147 rows;
  - 50/50: 1;
  - Interception: 0.02 %;
  - Dispossessed: 0.02 %.

  Under H1 every class except Pass and Carry is never predicted, for every family.

## 4. Confidence and probability analysis (§7.3)

| Cell | Conf. correct | Conf. wrong | Mean p_true | Mean rank of true | Top-1 | Top-2 | Top-3 | Top-5 | Errors with true at rank 2 | Errors with margin < 0.1 | Rows wrong with p_max ≥ 0.8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MARKOV\|H1 | .669 | .616 | .478 | 1.87 | .651 | .821 | .888 | .941 | 48.8 % | 6.5 % | 0.73 % |
| XGB\|H5 | .698 | .607 | .512 | 1.75 | .667 | .835 | .905 | .962 | 50.5 % | 13.0 % | 3.1 % |
| XGB\|H5+S+T | .740 | .562 | .558 | 1.66 | .684 | .849 | .917 | .973 | 52.2 % | 20.2 % | 3.4 % |
| NB\|H5 | .748 | .615 | .491 | 1.99 | .590 | .778 | .865 | .947 | 45.7 % | 13.6 % | 10.2 % |

**Incorrect decisions despite reasonable probabilities.** About half of all errors put the true class second.
With S+T, a fifth of the errors have a top-2 margin below 0.1. These are near-misses of the decision rule.

**Discrimination improves with information.** The confidence gap between correct and wrong predictions widens
from 0.05 (H1) to 0.18 (H5+S+T).

**Overconfidence occurs, but is concentrated.**
- **NB:** 10.2 % of all rows are wrong with p_max ≥ 0.8, consistent with evidence double-counting.
- **XGB|H5+S+T:** 3.4 % of rows are wrong with p_max ≥ 0.8. Its top-label ECE is 0.006, and the mean classwise
  ECE is 0.001. The reliability within those bins is therefore close to nominal: these errors are the expected
  fraction of a calibrated model.
- **Most extreme cases:** a Carry with no opponent within 16–18 m gets p(Pass) = 0.99 when the actual next record
  is an opponent's Pressure (examples C5).

**Systematic probability bias** is absent for the discriminative families (§1) and present for NB.

**Per-class calibration and rank** are in `all_cells_per_class.csv`: `classwise_ece`, `mean_p_true_given_true`,
`share_true_rank_le2_given_true`.
- Under H5+S+T the true class is in the top 2 for 96–99 % of Pass and Carry rows.
- The same holds for 54 % of Ball Recovery, 49 % of Shot, 46 % of Clearance and 68 % of Pressure rows.
- It holds for fewer than 30 % of Duel, Block, Goal Keeper, Foul Committed, Interception and 50/50 rows.

## 5. Current-event and transition analysis (§7.5)

### 5.1 Empirical transition structure

P(next | current), pooled over the 690,147 rows (`empirical_transitions.csv`; percentages):

| Current | Most likely next | 2nd | 3rd |
|---|---|---|---|
| Pass | Carry 66.1 | Pass 12.1 | Pressure 8.9 |
| Carry | Pass 72.8 | Pressure 20.8 | Miscontrol 1.9 |
| Ball Recovery | Carry 84.6 | Pass 5.5 | Shot 3.2 |
| Pressure | Pass 50.1 | Carry 19.2 | Dribble 5.6 |
| Clearance | Pass 40.1 | Ball Recovery 32.5 | Pressure 11.1 |
| Shot | Pass 43.5 | Block 28.9 | Goal Keeper 23.0 |
| Duel | Pass 52.1 | Clearance 28.2 | Shot 9.0 |
| Foul Committed | Pass 84.8 | Carry 8.2 | Shot 5.4 |
| Dispossessed | Pass 30.4 | Ball Recovery 27.5 | Carry 23.3 |
| Miscontrol | Pass 33.4 | Pressure 28.4 | Ball Recovery 27.2 |

**Key result.** For **every one of the 15 current classes**, the most probable next class under the *true*
empirical conditional distribution is Pass or Carry (`bayes_decision_under_empirical_transitions.csv`). Even an
oracle H1 model with the population transition matrix therefore predicts only two classes. Its recall is 0.866
(Pass), 0.916 (Carry) and **0 for the other 13**.

**Conclusion.** At H1, Pass/Carry dominance and the zero recall of all other classes are **fully explained by the
genuine transition structure combined with the argmax rule**.

### 5.2 Model-implied vs empirical transitions

The total-variation distance between the mean predicted P(· | current) and the empirical P(· | current) is
≤ 0.003 for Pass, Carry and Pressure in every focus cell. For rare current classes it reaches 0.01–0.05
(`focus_performance_by_current.csv`).

Context changes predictions *within* a current class: the number of distinct argmax labels per current class
grows from 1 (H1) to 3–12 (H5+S+T).

### 5.3 Where the information pays off

NLL by current event (XGB):

| Current event | H1 | H5 | H5+S+T |
|---|---|---|---|
| Pressure | 1.670 | 1.216 | 1.093 |
| Duel | 1.324 | 1.181 | 0.426 |
| Dribble | 1.145 | 1.147 | 0.909 |
| Carry | 0.846 | 0.772 | 0.655 |
| Pass | 1.259 | 1.209 | 1.089 |

- **History** helps most after Pressure: accuracy rises from 0.501 to 0.629.
- **Spatial information** helps most after Duel (accuracy 0.539 → 0.856) and after Dribble.
- **Little gain:** after Clearance, Block, Interception, Dispossessed and Shot, NLL falls by at most 0.06.

### 5.4 Transition-pair frequency groups

The 15 × 15 pairs are grouped by count: frequent ≥ 10,000 rows (8 pairs, 535,136 rows); intermediate
1,000–10,000; rare 100–1,000; very rare < 100 (94 pairs, 2,207 rows).

| Group | NLL: MARKOV\|H1 → XGB\|H5+S+T | Recall of true: MARKOV\|H1 → XGB\|H5+S+T |
|---|---|---|
| frequent | 0.732 → 0.608 | 0.773 → 0.793 |
| intermediate | 2.488 → 1.915 | 0.259 → 0.330 |
| rare | 3.419 → 2.728 | 0.012 → 0.155 |
| very rare | 5.480 → 4.778 | 0.000 → 0.002 |

### 5.5 Baselines — clearly distinguished

| Baseline | Definition | Strict NLL | Accuracy | Macro-F1 | Balanced accuracy | Classes predicted |
|---|---|---|---|---|---|---|
| Majority (deterministic) | always Pass, the globally most frequent class (in every training fold) | +∞ (412,807 zero rows) | 0.4019 | 0.0382 | 0.0667 | 1 |
| Empirical frequency FREQ (probabilistic majority) | p = smoothed training-class frequencies; argmax = Pass | 1.5962 | 0.4019 | 0.0382 | 0.0667 | 1 |
| Persistence (deterministic) | next = current | +∞ (651,018 zero rows) | 0.0567 | 0.0211 | 0.0211 | 15 |
| Persistence-prob (separately labelled) | p(e_t) = training-fold persistence rate r; remainder by training frequencies | 1.4170 | 0.6126 | 0.0945 | 0.1110 | 2 |
| First-order Markov MARKOV\|H1 | most probable transition given e_t | 1.1585 | 0.6505 | 0.1004 | 0.1188 | 2 |

**Persistence is the wrong mental model for this task.** The pooled persistence rate is 5.7 %, and Carry → Carry
is 0 % by StatsBomb convention. Models almost never predict "next = current":
- **MARKOV, MLR, XGB, MLP and LSTM focus cells:** the argmax equals the current class in 0.0–0.7 % of rows;
- **NB|H5 and HNB-hist-T:** about 2.4 %; up to 3.8 % in other HNB cells;
- **spatial-only XGB|S**, which does not see e_t: 23 %.

## 6. Observation-level examples (§7.4)

`observation_examples.md` gives 37 examples with ids, history, actual and predicted event, the full
15-class distribution, NLL and selected S/T values. They were selected by documented deterministic rules
(median rows, extreme quantiles), not by preference. `observation_example_category_sizes.csv` shows how common
each category is.

| Comparison | Share of rows improved |
|---|---|
| H1 → H5 | 63.3 % |
| H5 → H5+S | 65.8 % |
| H5+S → H5+S+T | 52.9 % |

**Large deteriorations are real but rare.** For example, a Pass → Duel row loses 1.7 nats when H5 replaces H1,
because the extra history makes the model more confident in Carry.

## 7. Summary of the behaviour diagnosis

1. **Pass/Carry overprediction is a decision-rule effect on calibrated probabilities.** It is not a probability
   bias (§1, §5.1).
2. **Minority-class discrimination is real and grows with information.** It grows with history and especially
   with S-GEO. It remains weak for Dribble, Miscontrol, Dispossessed, Interception, Foul Committed and 50/50.
3. **The errors are dominated by one football-semantic ambiguity:** whether the opponent's Pressure or the team's
   own Pass/Carry comes next.
4. **About half of all errors are near-misses** (the true class is ranked second).
