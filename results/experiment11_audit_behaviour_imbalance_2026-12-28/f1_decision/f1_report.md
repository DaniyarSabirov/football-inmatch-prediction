# F1 — nested decision-layer study (approved; executed 2026-12-28/29)

**Question.** The stored models give close-to-calibrated probabilities, but argmax decisions over-predict Pass and
Carry. How much do class-prior-adjusted decision rules change the decisions? What do they cost? How stable are
they when every parameter is chosen **without the evaluated fold's labels**?

**Protocol** (`configs/experiment11_phase2_v1.yaml`, F1; scripts `f1_inner_oof.py`, `f1_decision_layer.py`).

- **Probabilities are never modified.** Strict NLL, Brier and calibration are those of the stored benchmark cells.
- **Decision score.** s_c = log p_c − γ log π_c + b_c, decision argmax_c s_c, where π = class frequencies of the
  model's training rows.

| Rule | Parameters | Selection |
|---|---|---|
| R0 argmax | γ = 0, b = 0 | none |
| R1 prior power | γ ∈ {0, 0.05, …, 1.5}, b = 0 | inner macro-F1 |
| R2 prior power | same grid, b = 0 | inner balanced accuracy |
| R3 balanced Bayes rule | γ = 1, b = 0 | none |
| R4 class offsets | γ = γ\*, 15 offsets b by coordinate ascent | inner macro-F1 |

- **Nested inner CV.** For every outer fold v, the parameters are chosen on **inner OOF predictions** of v's 4
  training folds. Those predictions come from models trained with the stored cell's own protocol on 3 of the 4
  folds; 14 cells × 5 outer × 4 inner = **280 inner fits**. The labels of fold v never choose anything.
- **Cells.** MARKOV, MLR, XGB, MLP at H1 and H5; XGB and MLP at H5+S and H5+S+T; MLP\|H5+S+T seeds 1 and 2 (F5).
  LSTM and MLR with S/T were not included because of their cost; this is a limitation.
- **Uncertainty.** Paired match-level bootstrap, 304 matches, B = 1000.

**Data.** All in this directory:

| File | Contents |
|---|---|
| `f1_metrics.csv` | global decision metrics per cell and rule |
| `f1_per_class.csv` | P/R/F1, FPR, predicted share, all 15 classes |
| `f1_frequency_groups.csv` | frequency-group summaries |
| `f1_bootstrap_vs_argmax.csv` | paired differences against argmax |
| `f1_selected_parameters.csv` | parameters chosen per outer fold |
| `f1_inner_vs_outer.csv` | selection optimism |
| `f1_seed_robustness.csv` | F5 seed comparison |

## 1. Main results (pooled over 5 outer folds; probabilities identical to the benchmark)

| Cell | Rule | Macro-F1 | Balanced accuracy | Accuracy | Pass + Carry share (actual 0.732) |
|---|---|---|---|---|---|
| XGB\|H5+S+T | R0 argmax | 0.2361 | 0.2158 | 0.6835 | 0.911 |
| | R1 (γ = 0.45 in all folds) | 0.3113 | 0.3438 | 0.6461 | 0.733 |
| | R2 (γ = 1.0–1.1) | 0.2340 | 0.4296 | 0.3886 | 0.345 |
| | R3 (γ = 1) | 0.2460 | 0.4289 | 0.4274 | 0.390 |
| | R4 | **0.3184** | 0.3380 | 0.6341 | 0.706 |
| MLP\|H5+S+T | R0 / R1 / R4 | 0.2232 / 0.3007 / 0.3116 | 0.2079 / 0.3435 / 0.3317 | 0.6822 / 0.6385 / 0.6338 | — |
| MARKOV\|H1 | R0 / R1 / R4 | 0.1004 / 0.1694 / 0.1753 | 0.1188 / 0.2271 / 0.2274 | 0.6505 / 0.5804 / 0.5727 | 1.000 / 0.788 / 0.779 |

All 14 cells and 5 rules are in `f1_metrics.csv`.

**Paired differences vs argmax** (95 % bootstrap CIs; XGB\|H5+S+T):

| Rule | Δ macro-F1 | Δ balanced accuracy | Δ accuracy |
|---|---|---|---|
| R1 | +0.075 [+0.073, +0.077] | +0.128 [+0.126, +0.130] | −0.037 [−0.039, −0.036] |
| R4 | +0.082 [+0.080, +0.085] | +0.122 [+0.120, +0.125] | −0.049 [−0.051, −0.048] |
| R3 | +0.010 [+0.008, +0.012] | +0.213 [+0.210, +0.217] | −0.256 [−0.260, −0.253] |

Every CI excludes 0.
- **R1 and R4** improve macro-F1 in every cell.
- **R3 changes sign:** its Δ macro-F1 is negative in every H1 cell (MARKOV −0.031, MLR −0.031, XGB −0.030, MLP −0.006) and
  positive in every other cell (+0.010 to +0.060) (F8 #6).

## 2. Stability of the selected parameters

- **The selected parameters are almost constant across folds.**
  - γ\*(macro-F1) decreases with information: 0.60–0.80 at H1, 0.55–0.70 at H5, 0.40–0.50 at H5+S and H5+S+T.
  - γ\*\*(balanced accuracy) is always 0.95–1.15, as decision theory predicts (γ = 1 maximises expected balanced
    accuracy for calibrated p).
- **Inner-to-outer optimism is small.** The inner macro-F1 of the selected rule minus its outer macro-F1 is
  0.0012 on average for R1 (sd 0.0042, max 0.013) and 0.0040 for R4 (max 0.040).
- **The cross-fitted estimates of the Stage 6 report are confirmed** by the nested study (XGB\|H5+S+T):
  - fitted class weights: 0.3187 cross-fitted (Stage 6) vs R4 0.3184 nested;
  - prior power: fixed γ = 0.5 gave 0.3099, nested R1 (γ = 0.45) gives 0.3113.
- **Seed robustness (F5).** MLP\|H5+S+T R1 macro-F1 for seeds 0 / 1 / 2 is 0.3007 / 0.3004 / 0.3030, and R4 is
  0.3116 / 0.3121 / 0.3125. The seed range (≤ 0.003) is small against the rule effect (+0.08).

## 3. Trade-offs across the 15 classes (XGB\|H5+S+T; `f1_per_class.csv`)

Frequency groups (frequent = Pass, Carry; intermediate = Pressure, Ball Recovery; infrequent = the other 11),
group means of per-class values:

| Rule | Recall: freq / interm / infreq | Precision: freq / interm / infreq | FPR: freq / interm / infreq | Predicted share: freq / interm / infreq |
|---|---|---|---|---|
| R0 argmax | .888 / .206 / .095 | .707 / .433 / .347 | .211 / .019 / .001 | .911 / .062 / .027 |
| R1 | .783 / .404 / .253 | .774 / .378 / .202 | .132 / .048 / .009 | .733 / .141 / .125 |
| R3 (γ = 1) | .469 / .295 / .446 | .872 / .331 / .112 | .040 / .047 / .040 | .390 / .128 / .482 |
| actual shares | — | — | — | .732 / .162 / .106 |

**Per class under R1 vs argmax:**
- Shot recall .293 → .529 (precision .555 → .321);
- Goal Keeper recall .071 → .397;
- Dispossessed recall .007 → .230;
- Pressure recall .129 → .270;
- Pass recall .803 → .636, while Pass precision rises .716 → .821.

**50/50 and Interception stay poor in precision and F1 under every rule.**
- Recall: R1 0.045 / 0.051; R2 / R3 raise it to 0.63 / 0.55 (50/50) and 0.53 / 0.48 (Interception).
- Precision: 50/50 ≤ 0.034 throughout. Interception: 0.383 on only 141 argmax decisions, 0.151 (R1), 0.076 (R4) and
  ≤ 0.039 only under R2 / R3 (errata X9).
- This is consistent with limited separability at very low base rates (50/50: 0.08 %). The cause was not isolated;
  the one-vs-rest AUC of 50/50 is 0.95.

**Interpretation.**
- **R1 is a balanced compromise.** It roughly restores the actual class mix of the decisions (73 % Pass + Carry),
  although that was not a target. It raises minority recall about 2.5× at the cost of about 0.15 lower minority
  precision and 3.7 percentage points of accuracy.
- **R3 maximises balanced accuracy** but over-predicts the infrequent classes (48 % of decisions for 10.6 % of the
  events), at very low precision (0.11).
- **No rule improves every metric.** The choice of rule is a choice of objective, not a correction of the model.

## 4. Conclusions (scope: nested development-CV estimates; no held-out confirmation. The rule family and grids were specified after the Stage 6 cross-fitted results on the same development data were known)

1. **Decision rules alone move the decision metrics substantially, and reproducibly.** With nested selection, a
   one-parameter prior-power rule raises macro-F1 by +0.063 to +0.093 in every cell (smallest MLP\|H1, largest
   XGB\|H5), with accuracy costs of 0.037–0.070. The original probabilities and all proper scores are unchanged.
2. **These gains match or exceed those of weighted training in the pilot,** which also costs log loss. The
   decision layer is therefore the recommended place for a class-imbalance treatment in this task (a
   recommendation based on development evidence).
3. **Recommended reporting for the thesis.** Keep argmax as the accuracy-optimal reference. Report R1 (macro-F1
   objective) and R3 (balanced-accuracy objective) as separately labelled decision layers, with the per-class
   trade-off table. Never score decision scores as probabilities.
4. **Limitations.**
   - LSTM and MLR with S/T are not covered.
   - One prior-power family plus free class offsets was tested; cost matrices from domain experts were not.
   - The bootstrap treats the 304 matches as exchangeable.
