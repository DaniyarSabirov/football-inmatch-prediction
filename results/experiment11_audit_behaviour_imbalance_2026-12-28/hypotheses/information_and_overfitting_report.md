# Research Task C — H1 versus additional information, feature ablation, overfitting and regularisation

Experiment 11, 2026-12-28.

**Data.**

| Script | Outputs |
|---|---|
| `scripts/experiment11/information_comparisons.py` | `information_comparisons.csv` (140 matched comparisons), `information_deteriorations.csv` |
| `scripts/experiment11/evaluate_pilot.py` | `../pilot/pilot_comparisons.csv` (ablations), `../pilot/pilot_proxy.csv`, `../pilot/pilot_learning_curve.csv` |
| `scripts/experiment11/generalization_gap.py` | `generalization_gap.csv`, `regularization_sensitivity.csv` |

**Method.** All comparisons are matched: identical rows, folds and training protocol. Uncertainty comes from a paired
match-level bootstrap (304 matches, B = 1000, seed 7); intervals are 95 % percentile intervals. Δ = larger − smaller
information set; for NLL, Δ < 0 is an improvement. The comparisons are descriptive and exploratory. No
multiplicity-adjusted confirmatory claim is made.

## 1. Theory: more information cannot hurt the optimum, but can hurt a trained model

For any extra feature Z, I(Y; X, Z) ≥ I(Y; X), so the conditional entropy satisfies H(Y | X, Z) ≤ H(Y | X). The
population-optimal predictor's expected log loss can therefore never increase when information is added.

A *trained* model q̂ has expected log loss E[−log q̂(Y | X)] = H(Y | X) + E_X[KL(p(· | X) ‖ q̂(· | X))]:

| Term | Name | Effect of adding a feature |
|---|---|---|
| H(Y \| X) | irreducible | can only decrease |
| E_X[KL(p ‖ q̂)] | estimation / approximation error | can **increase** |

The second term can increase through four mechanisms:
1. **Variance:** more parameters, or sparser contexts per training row.
2. **Misspecification:** for example, NB's independence assumption gets worse as correlated features are added.
3. **Optimisation and selection effects.**
4. **Distribution or representation problems.**

"More information made model M worse" is therefore a statement about M's *estimation* on a finite sample. It says
nothing about the information content. Optimal population-level prediction and finite-sample estimation must be
kept apart.

## 2. Is the supervisor's concern ("H1 is sometimes better") correct?

**Yes, for specific families. No, for the discriminative families.**

### 2.1 Cases where more information is significantly worse in strict NLL (95 % CI excludes 0)

| Family | Comparison | ΔNLL [95 % CI] | Share of matches improved | Other metrics |
|---|---|---|---|---|
| NB (≡ HNB-* without S) | H1 → H2 | +0.0317 [+0.0299, +0.0337] | 3 % | macro-F1 +0.027, balanced accuracy +0.015, accuracy −0.052 |
| NB | H2 → H5 | +0.0908 [+0.0893, +0.0923] | 0 % | macro-F1 +0.027, accuracy −0.008 |
| NB | H1 → H5 | **+0.1225** [+0.1198, +0.1253] | 0 % | macro-F1 +0.053, accuracy −0.060 |
| HNB-hist / HNB-gauss | H_w → H_w+S-GEO | +2.83 to +2.92 | 0 % | macro-F1 +0.02–0.07, accuracy −0.15 to −0.23 |
| HNB-hist-T / HNB-gauss-T (temperature-scaled) | H_w → H_w+S-GEO | +0.63 to +0.78 | 0 % | as above |
| HNB-* | H5+S → H5+S+S-VIS | +0.018 to +0.18 (HNB-gauss: +∞) | — | — |
| HMM | H_w → H_w + zone emission (S-DISC-ZONE) | +0.111 to +0.173 | 0 % | all decision metrics worse |
| SMARKOV [S-DISC-ZP] | H2 → H5 | +0.0216 [+0.0206, +0.0226] | 0.7 % | macro-F1 +0.008 |
| T-MARKOV [T-DISC] | H2 → H5 | +0.0052 [+0.0043, +0.0060] | 24 % | macro-F1 +0.019 |
| ST-MARKOV [S-DISC-ZP × T-DISC] (new) | H2 → H5 | +0.0245 [+0.0235, +0.0254] | 0.3 % | macro-F1 +0.011 |
| ST-MARKOV | SMARKOV\|H1+S → +T | +0.0012 [+0.0009, +0.0014] | 32 % | all decision metrics slightly worse |
| MLP | H1+S → H1+S+T | +0.0011 [+0.0006, +0.0015] | 40 % | macro-F1 +0.002 |
| LSTM-fusion | H1+S → H1+S+T | +0.0009 [+0.0005, +0.0014] | 40 % | macro-F1 −0.004, balanced accuracy −0.004 |

### 2.2 Cases where more information always helped in strict NLL

Every history and every spatial addition for MARKOV, MLR, XGB, MLP, LSTM-fusion and RF-mix improved NLL, with the
CI excluding 0:

| Family | H1 → H5 | H5 → H5+S | H5+S → H5+S+T |
|---|---|---|---|
| XGB | −0.106 | −0.114 | −0.008 |
| MLP | −0.107 | −0.114 | −0.006 |
| LSTM | −0.108 | −0.108 | −0.005 |
| MLR | −0.056 | −0.076 | −0.003 |
| MARKOV | −0.092 (H2 → H5 only −0.0009 [−0.0017, −0.0002]) | — | — |

Usually all 304 matches improve.

**Exceptions within these families.**
- The temporal block **at w = 1** does nothing measurable: XGB, MLP and LSTM H1 → H1+T is within ±0.0008. At
  w = 1 the aligned T_1 block contains only the clock, no gaps.
- S-VIS on top of S-GEO changes XGB by 0.0000 [−0.0003, +0.0002].

**Accuracy can fall while NLL improves.**
- MLR H1 → H5: accuracy −0.0014 with the CI excluding 0, while NLL improves by −0.056.
- NB H1 → H5: macro-F1 +0.053 with NLL **worse**.

The metrics measure different things, and any single one can mislead.

### 2.3 Mechanisms (supported, not proven causal)

**NB.** It is the only *well-calibrated-at-H1, worse-at-H5* family. The H_w lag factors are strongly dependent
given y: lags are consecutive events of one sequence. The naive product counts the shared evidence repeatedly.
This is consistent with:
- mean-probability bias (Dispossessed ×1.28, 50/50 ×1.33);
- 10.2 % of rows wrong with p_max ≥ 0.8;
- ECE 0.11;
- a temperature fit of T > 1 that removes part of the loss (1.281 → 1.246).

With S-GEO the double counting is extreme: there are **exact** duplicate features (Audit B), and T ≈ 5 is needed.
A de-duplicated or weighted-NB ablation would be needed for a causal claim.

**Discretised count models (SMARKOV, T-MARKOV, ST-MARKOV, and nearly MARKOV) at H5.**
- The hard back-off uses the longest context with ≥ 20 rows. With a state of 36–216 levels, long contexts have
  few rows and noisy Lidstone estimates.
- Observed level shares: H5+S-DISC-ZP uses the full (c_5, q) context for 69 % of rows (Audit A).
- This is finite-sample estimation error, consistent with §1. An interpolated (hierarchical) back-off is the
  standard remedy and is a proposed experiment.

**HMM + zone emission.** Factorised emission B^E·B^Z with zones only at the last position, trained by EM on
sequence likelihood. The zone factor shifts the state posterior toward explaining the zone, not the next event.
EM is single-seed and unconverged. This explanation is consistent with the data, but not isolated.

**MLP/LSTM at H1+S+T.** The clock-only T_1 block carries almost no information. A Δ of +0.001 is of the size of
the seed variation: across 3 seeds in Exp 10, the range of strict NLL is 0.0006–0.0011 nats for MLP and LSTM at
H5+T and H5+S+T. This is not evidence of a real effect.

### 2.4 Formatting of the earlier tables (the likely source of the confusion)

The comprehensive report's "Unified comparison I" (`reports/comprehensive_results_2026_12_16/tables/tex/compact_hs.tex`)
bolds the **lowest value per column**.
- In the H1 column, seven families tie at 1.1585 to 4 decimals (MARKOV, NB, four HNB variants, MLR), so all
  seven are bold.
- For MARKOV, MLR, NB and all HNB variants, this H1 cell is the **only** bold cell in the row. Read row-wise it
  says "H1 is best".
- That is true for NB and HNB, but **false for MARKOV and MLR**: their H5 is better by 0.092 and 0.056 nats.

The revised tables (`../tables/revised_tables.md`) therefore use no bold. They report a row-wise "best in row"
column and a column-wise "best in column" footer separately, with ties stated.

## 3. Controlled ablation — how much each information block contributes (MLP, all 5 folds)

All ablations use the identical rows and folds, and the same MLP candidate and training rules. The FLAT path feeds
the one-hot blocks next to the preprocessed S/T block; it has the same function class as the embedding sum.

| Configuration | Strict NLL | Macro-F1 | Balanced accuracy | Accuracy | Macro AP |
|---|---|---|---|---|---|
| FREQ (no input) | 1.5962 | 0.038 | 0.067 | 0.402 | 0.066 |
| T5 only (clock + 4 gaps) | 1.4889 | 0.073 | 0.085 | 0.469 | 0.112 |
| lags e_{t−4..t−1} only (no e_t) | 1.4284 | 0.083 | 0.099 | 0.542 | 0.121 |
| S only (MLP\|S-GEO, stored Exp 9) | 1.3774 | 0.112 | — | 0.493 | — |
| S + T5 (no event history) | 1.2486 | 0.138 | 0.132 | 0.563 | 0.200 |
| e_t only (MLP\|H1, stored) | 1.1594 | 0.100 | 0.119 | 0.650 | 0.156 |
| lags + S + T5 (no e_t) | 1.1167 | 0.166 | 0.156 | 0.624 | 0.234 |
| H5 = e_t + lags (FLAT) | 1.0520 | 0.131 | 0.139 | 0.667 | 0.204 |
| H5 + S + T5 (FLAT) | 0.9315 | 0.218 | 0.203 | 0.682 | 0.292 |

### Decomposition (nats per row; paired 95 % CIs in `pilot_comparisons.csv`)

**Current event.** Taken alone, e_t is worth 1.5962 − 1.1585 = **0.438 nats**: 27 % of the class entropy, and 66 %
of the total gain of the best model (1.596 − 0.932 = 0.665).

**The other blocks, given everything else.**

| Block added | Given | Gain (nats) | 95 % CI |
|---|---|---|---|
| e_t | lags | 0.376 | [0.374, 0.380] |
| e_t | lags + S + T | 0.185 | [0.183, 0.188] |
| lags | e_t (H1 → H5, stored MLP) | 0.107 | — |
| S + T | H5 | 0.121 | [0.119, 0.122] |
| T | H5 + S (stored MLP) | 0.006 | — |

**Proxies of the current event** (`pilot_proxy.csv`). Networks trained to predict e_t itself from blocks without
it recover:

| Blocks | Accuracy for e_t | Share of e_t's entropy explained |
|---|---|---|
| lags | 0.663 | 33.8 % |
| S | 0.600 | 35.9 % |
| T5 | 0.546 | 17.3 % |
| S + T5 | 0.729 | 53.5 % |
| lags + S + T5 | 0.831 | **70.7 %** |

S-GEO contains the actor point, which is the annotated event location, and local pressure. T contains zero gaps,
which by StatsBomb convention mark a Carry that follows its on-ball predecessor. Configurations "without the
current event" are therefore **not** free of current-event information. They must not be read as "how well can we
predict without knowing the current event".

**Answer to the supervisor's question (current-event dependency).**
- The models do rely heavily on e_t, and correctly so: it is the single most informative variable.
- They do **not** use *only* e_t. With S+T present, removing e_t costs 0.185 nats rather than 0.376, because
  S+T partly encode e_t.
- Every flexible model gains ≥ 0.2 nats beyond H1.
- "Excessive" reliance would mean a model ignoring available context. The flexible models do not, as the S/T gains
  show. The exceptions are the count families, whose context use is limited by sparsity.

## 4. Overfitting and regularisation (Hypothesis 5)

### 4.1 Training vs validation NLL

Mean over folds (`generalization_gap.csv`; MLP rows from `pilot_learning_curve.csv`, fold 0):

| Model | Train NLL | Validation NLL | Gap | Inner-curve rise from minimum to stop |
|---|---|---|---|---|
| MLR\|H1 | 1.1581 | 1.1585 | 0.0004 | — |
| MLR\|H5 | 1.1009 | 1.1029 | 0.0020 | — |
| MLR\|H5+S-GEO | 1.0236 | 1.0270 | 0.0034 | — |
| XGB\|H1 | 1.1583 | 1.1586 | 0.0004 | 0.0000 |
| XGB\|H5 | 1.0419 | 1.0523 | 0.0104 | 0.0000 |
| XGB\|H5+S-GEO | 0.8725 | 0.9387 | **0.0662** | 0.0005 |
| XGB\|S-GEO | 1.2957 | 1.3791 | 0.0833 | 0.0004 |
| MLP\|H5+S+T (fit rows vs validation) | 0.906 | 0.933 | 0.027 | early stopping at epoch 23 |

**Interpretation.**
- The flexible models fit training data better than unseen matches, and the gap grows with the features.
- But the validation loss is still the *lowest* for the richest configuration.
- Early stopping holds the inner validation curve within 0.0005 nats of its minimum.
- A gap alone is not harmful overfitting. Harmful overfitting would show as validation loss rising with
  capacity or features. That is observed **only** for NB/HNB, the HMM zone emission and the discretised H5 chains
  (§2), where the mechanism is misspecification or sparsity.

### 4.2 Regularisation sensitivity

**Stored tuning arms** (`regularization_sensitivity.csv`; inner pooled NLL, 5 folds):
- **MLR:** C ∈ {1, 10, 100} differs by ≤ 0.0002.
- **XGB:** θ_A / θ_B / θ_C differ by ≤ 0.0015 (H5) and ≤ 0.0023 (H5+S-GEO).
- **Exp 9 neural candidates:** mean stopping-set NLL over 5 folds.
  - **MLP:** the fixed candidate is the best of the three, or within 0.0003 of the best (H5: 1.0447 vs 1.0449 and
    1.0453; H5+S-GEO: 0.9293 vs 0.9294 and 0.9337).
  - **LSTM:** the fixed candidate is within 0.0002 at H5. At H5+S-GEO it is 0.0018 worse than candidate 0
    (0.9350 vs 0.9332), a small hint of tuning headroom for the LSTM only.

**Pilot** (MLP\|H5+S+T): weight decay 0 or 1e-3 instead of 1e-4 gives ΔNLL +0.0001 [−0.0003, +0.0005] and
+0.0002 [−0.0002, +0.0007]. No measurable effect.

### 4.3 Learning curve

Training-match subsampling, match-grouped, with the stopping set and the outer evaluation population fixed:

| Fraction of fit matches | MLP\|H5 ΔNLL vs 100 % | MLP\|H5+S+T ΔNLL vs 100 % |
|---|---|---|
| 25 % (~125k rows) | +0.0065 [+0.0060, +0.0069] | +0.0249 [+0.0240, +0.0260] |
| 50 % (~249k rows) | +0.0026 [+0.0023, +0.0030] | +0.0107 [+0.0101, +0.0114] |

The richer configuration benefits **more** from data, and its curve has not flattened at 100 %. That is
consistent with a data-limited model; it does not exclude some overfitting (errata X5). More training data — the unused development rows without
a current 360 snapshot are excluded by protocol, so this means more matches — would be expected to help mostly
the spatio-temporal models.

**Verdict on H5 (overfitting).**
- **No evidence of harmful overfitting** for MLR, XGB, MLP and LSTM in the tested ranges; a train–validation gap
  exists and grows with the features. RF-mix gets worse with some added features (§5), cause not isolated (errata X5).
- **Supported, as finite-sample estimation error,** for the count models with sparse contexts at H5.
- **NB/HNB:** misspecification rather than overfitting.

## 5. Addendum after phase 2 (2026-12-29)

**New cases where more information is significantly worse** (paired 95 % CI excludes 0):

| Family | Comparison | ΔNLL [95 % CI] | Note |
|---|---|---|---|
| RF-mix | H1 → H1+T | +0.0786 [+0.0776, +0.0797], every match worse | clock-only T_1 block; family-specific (other families ±0.001) |
| RF-mix | H1+S → H1+S+T | +0.0032 [+0.0030, +0.0034] | as above |
| RF-mix | H2+S → H5+S (stored Exp 9 cells) | +0.0135 [+0.0131, +0.0138], every match worse | not tested in the Stage 6 report |
| RF-mix | H2+S+T → H5+S+T | +0.0094 [+0.0091, +0.0098], every match worse | — |

**Resolved by better estimation (F3).** With interpolated smoothing, the H2 → H5 deteriorations of the discretised
chains disappear:

| Family | ΔNLL H2 → H5 under hd |
|---|---|
| SMARKOV | −0.0026 |
| T-MARKOV | −0.0116 |
| ST-MARKOV | +0.0003 [−0.0002, +0.0007] |
| MARKOV | −0.0141 |

So these deteriorations are attributable to the hard back-off estimator: swapping only the estimator removes them.
This is consistent with finite-sample sparsity.

**Explained by double counting (F4).**
- **NB H1 → H5:** down-weighting the history factors (η_H = 0.6) removes about two thirds of NB's H5 penalty
  (−0.080 of +0.122). NB\|H5 remains worse than NB\|H1 (+0.042).
- **HNB + S:** de-duplication and spatial evidence weighting remove most of the +2.8-nat degradation.
  - The raw weighted variant improves on NB\|H5 (−0.020).
  - The temperature-scaled counterpart does not improve on the tempered, history-weighted NB (+0.020).
  - Whether down-weighted spatial evidence adds value to NB therefore remains open.
