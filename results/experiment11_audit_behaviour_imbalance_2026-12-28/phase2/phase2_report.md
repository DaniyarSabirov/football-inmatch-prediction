# Experiment 11 phase 2 — F2 (RF temporal), F3 (Markov smoothing), F4 (NB ablation), F5 (seeds), item 8 (calibration)

Approved 2026-12-28. Protocols: `configs/experiment11_phase2_v1.yaml`. Deviations: `../decision_log.md` #18–#24.

**Data.** `phase2_metrics.csv`, `phase2_per_class.csv`, `phase2_comparisons.csv` (paired match bootstrap,
B = 1000), `f3_selected.csv`, `f4_selected.csv`. Item 8 is in `../calibration/`.

**Status.** All results are development-CV estimates on the identical 690,147 rows.
- F2 completes the benchmark under the stored protocol.
- F3 and F4 are new estimators and ablations with nested parameter selection.
- **F3 and F4 are exploratory with respect to model choice.** They show what better smoothing and de-duplication
  achieve; they are not confirmed against a held-out set.

## F2 — Random Forest on +T and +S+T

**Protocol.** Experiment 9's RF unchanged: candidate C, OOB λ for RF-mix, seeds paired with the stored baselines.
A gate reproduced the stored RF\|H5 fold 0 bitwise.

**Storage.** Float32. The RF-orig zeros are genuine; RF-mix probabilities are at least λπ, so they are unaffected.

| Configuration | RF-mix strict NLL | RF-orig strict NLL (rows with a zero true-class probability) | RF-mix macro-F1 | RF-mix balanced accuracy |
|---|---|---|---|---|
| H1+T | 1.2372 | ∞ (86) | 0.108 | 0.123 |
| H2+T | 1.0672 | 1.0672 (0) | 0.116 | 0.129 |
| H5+T | 1.0491 | ∞ (2) | 0.116 | 0.129 |
| H1+S+T | 1.0161 | ∞ (59) | 0.182 | 0.174 |
| H2+S+T | **0.9588** | ∞ (27) | 0.193 | 0.180 |
| H5+S+T | 0.9683 | ∞ (17) | 0.181 | 0.171 |

**Matched effects for RF-mix** (95 % CI):

| Window | T added | T added given S |
|---|---|---|
| H1 | **+0.0786** [+0.0776, +0.0797], every match worse | +0.0032 [+0.0030, +0.0034] |
| H2 | −0.0173 [−0.0180, −0.0166] | −0.0029 |
| H5 | −0.0191 [−0.0196, −0.0186] | −0.0070 |

**Interpretation.**
- **At H1 the aligned T block holds only the clock.** It has no gaps, and the unbounded-depth forest with √d
  feature sampling splits on the uninformative continuous match time. This is a family-specific failure (MLP and
  XGB were within ±0.001 at H1+T), consistent with RF overfitting on noise features but not isolated.
- **RF-mix at H5 is worse than at H2 when S is present:**
  - H2+S → H5+S (Exp 9 cells): +0.0135 [+0.0131, +0.0138];
  - H2+S+T → H5+S+T: +0.0094 [+0.0091, +0.0098];
  - in both cases all 304 matches are worse.

  This is a further "more history hurts" case, missed in the Stage 6 report.
- **RF remains behind the gradient-boosted and neural families** at every window: 0.9588 vs XGB 0.9348 at H2+S+T.

## F3 — smoothing and back-off for the count chains

**Estimators.**
- **hd:** interpolated hierarchical Dirichlet.
- **ad:** interpolated absolute discounting.
- **hard:** the historical hard back-off, now with (α, n_min) tuned.

All parameters were chosen by nested inner CV. The grids were extended once where an inner selection hit an edge;
every extended selection was interior except T-MARKOV hard\_ext at H1, which selects n_min = 2000 (the upper edge of
the extended grid) in all 5 folds; its effect is negligible (1.157973 vs 1.158038) (F8 #2; decision log #21).

**Selected parameters.**
- **hd:** β = 200 at H5 in every family and fold. At H1 / H2: MARKOV 5 / 20, SMARKOV and ST-MARKOV 50 / 50,
  T-MARKOV 200 / 20–50.
- **hard:** n_min = 200 at H5 for MARKOV and T-MARKOV, 50 for SMARKOV and ST-MARKOV; the stored cells used 20.
- **ad:** d = 0.9 at H5.

**Strict NLL:**

| Family [state] | H1: stored / hd | H2: stored / hd | H5: stored / hd / hard-tuned / ad | H5: hd vs stored [95 % CI] |
|---|---|---|---|---|
| MARKOV | 1.1585 / 1.1585 | 1.0678 / 1.0681 | 1.0669 / **1.0541** / 1.0571 / 1.1006 | −0.0129 [−0.0135, −0.0122] |
| SMARKOV [S-DISC-ZP] | 1.0852 / 1.0851 | 1.0139 / 1.0137 | 1.0355 / **1.0111** / 1.0219 / 1.1388 | −0.0244 [−0.0252, −0.0235] |
| T-MARKOV [T-DISC] | 1.1581 / 1.1581 | 1.0580 / 1.0585 | 1.0632 / **1.0468** / 1.0506 / 1.1110 | −0.0164 [−0.0171, −0.0157] |
| ST-MARKOV [S-DISC-ZP × T-DISC] | 1.0863 / 1.0857 | 1.0112 / 1.0101 | 1.0357 / **1.0104** / 1.0227 / 1.1630 | −0.0253 [−0.0262, −0.0244] |

**H2 → H5 deterioration, under each estimator:**

| Family | Stored hard back-off (n_min 20) | hd |
|---|---|---|
| SMARKOV | +0.0216 | −0.0026 [−0.0030, −0.0021] |
| T-MARKOV | +0.0052 | −0.0116 |
| ST-MARKOV | +0.0245 | +0.0003 [−0.0002, +0.0007] (no longer significant) |
| MARKOV | −0.0009 | −0.0141 |

**Conclusions (exploratory).**
1. **The "more history hurts" pattern of the count chains is attributable to the hard back-off estimator.**
   Swapping only the estimator (same rows, features, folds) removes it. Under hd, H2 → H5 improves for SMARKOV
   and T-MARKOV, and for ST-MARKOV it is +0.0003, with a CI including 0: removed, not reversed. This is consistent
   with the finite-sample-sparsity explanation (H5). The stored MARKOV never deteriorated (−0.0009).
2. **Interpolated smoothing improves every count chain at H5** by 0.013–0.025 nats and leaves H1/H2 unchanged
   (|Δ| ≤ 0.0011; the largest is ST-MARKOV H2, −0.0011). Tuning the hard back-off (α and n_min) recovers 51–77 % of
   the gain (MARKOV 76 %, SMARKOV 56 %, T-MARKOV 77 %, ST-MARKOV 51 %).
3. **Absolute discounting without continuation counts is clearly worse** and is not recommended.
4. **Even the best count chain stays behind the flexible models:** ST-MARKOV-HD\|H5+S-DISC-ZP+T-DISC 1.0104 vs XGB\|H5+S+T 0.9306.
   The discretised state carries much less spatial information than S-GEO.
5. **Macro-F1 falls slightly under hd at H5** (−0.008 to −0.020). Stronger smoothing makes predictions less
   extreme. This is consistent with a decision-rule effect (F1 was not applied to the F3 cells).

## F4 — Naive-Bayes de-duplication and evidence weighting (tests H7)

**Base.** HNB-hist\|H5+S-GEO (40 columns). Strict NLL; paired 95 % CIs against the stored 40-column cell.

| Variant | Columns | HNB-hist (raw) | Δ vs stored | HNB-hist-T (temperature) | Δ vs stored | Share of rows wrong with p_max ≥ 0.8 (raw) |
|---|---|---|---|---|---|---|
| stored | 40 | 4.1303 | — | 1.8791 | — | 23.7 % |
| V1: exact duplicates removed | 38 | 3.8973 | −0.233 [−0.238, −0.228] | 1.8533 | −0.026 | 22.5 % |
| V2: \|r\| > 0.95 partners removed | 35 | 3.4404 | −0.690 [−0.705, −0.675] | 1.7985 | −0.081 | 20.4 % |
| V3: greedy \|r\| ≤ 0.8 | 26 | 2.4463 | −1.684 [−1.722, −1.649] | 1.6291 | −0.250 | 15.4 % |
| V4: all 40 columns, spatial block weight η | 40 (η = 0.05, interior after extension) | 1.2608 | −2.870 [−2.937, −2.807] | 1.2192 | −0.660 | 10.0 % |

- **HNB-gauss** (sensitivity) shows the same monotone pattern: raw 4.20 → 4.05 → 3.75 → 2.73. These NLLs come
  from float64 fold metadata because of a float32 storage defect (decision log #23); there are no CIs for them.
- **History exponent (NB\|H5):**
  - η_H = 0.6 (interior) gives 1.2008 vs 1.2810, Δ −0.080 [−0.082, −0.078];
  - it remains worse than NB\|H1 (1.1585): +0.042 [+0.041, +0.044].
- **Spatial evidence at weight 0.05:** NB\|H5 → HNB-hist V4ext\|H5+S gives −0.020 [−0.021, −0.020], with every
  match improving.
  - **The temperature-scaled counterpart does not improve.** NB-T\|H5 with the tuned history exponent (1.1990) →
    HNB-hist-T V4ext (1.2192) is **+0.0202 [+0.0188, +0.0217]**, with only 5.3 % of matches improving.
  - The two comparisons differ in the history weight: η_H = 0.6 in NB-η, 1 in V4. So whether down-weighted spatial
    evidence helps NB beyond what a combined history and spatial weighting achieves **remains open** (F8 #1).

**Conclusions.**
1. **Removing redundant columns monotonically reduces NB's loss and its confident errors** (dose–response). A
   single evidence weight η ≈ 0.05 on the spatial block removes most of the failure. This is **consistent with H7**
   (double-counted, correlated evidence). It is not a causal isolation: the V1 → V3 dose-response confounds the
   number of removed columns with their identity, and η corrects over-confidence from any misspecification.
2. **The history part of NB is also over-counted:** the optimal η_H is 0.6.
3. **Even the best NB variant** (1.199–1.219) is far from MLR (1.0270) and XGB (0.9387) at H5+S.
   The independence model remains a poor fit; NB is kept as a documented negative baseline.

## F5 — seed robustness

**Stored MLP\|H5+S+T seeds (Exp 10):** strict NLL range 0.0006–0.0011 across 3 seeds.

**F1 decision rules on MLP\|H5+S+T, seeds 0 / 1 / 2:**

| Rule | Macro-F1 | Balanced accuracy |
|---|---|---|
| R1 | 0.3007 / 0.3004 / 0.3030 | 0.3435 / 0.3463 / 0.3400 |
| R4 | 0.3116 / 0.3121 / 0.3125 | — |

The selected γ (0.40–0.50) is the same within ±0.05.

**The decision-layer conclusions are seed-robust.** Seed variation (macro-F1 ≤ 0.0026, balanced accuracy 0.0064) is
more than 10× smaller than the rule
effects (+0.08 macro-F1, +0.13 balanced accuracy).

## Item 8 — calibration beyond the mean (`../calibration/`)

Mean predicted probability ≈ class frequency is necessary, not sufficient. The full analysis gives:

| Cell | Mean classwise ECE (equal-mass) | Range of class calibration slopes | Mean one-vs-rest AUC | Σ REL (Murphy) | Max conditional gap (given e_t) |
|---|---|---|---|---|---|
| MARKOV\|H1 | 0.0011 | 0.99–1.00 | 0.799 | 0.0001 | 0.004 |
| MLR\|H5 | 0.0055 | 0.96–1.07 | 0.849 | 0.0042 | 0.006 |
| XGB\|H5+S+T | 0.0010 | 0.93–1.08 | 0.914 | 0.0001 | 0.039 |
| MLP\|H5+S+T | 0.0010 | 0.83–1.01 | 0.915 | 0.0001 | 0.029 |
| LSTM\|H5+S+T | 0.0008 | 0.83–1.01 | 0.912 | 0.0001 | 0.029 |
| RF-mix\|H5+S | 0.0068 | **1.13–1.46** (under-confident) | 0.908 | 0.0031 | 0.189 |
| NB\|H5 | 0.0168 | **0.44–0.83** (over-confident) | 0.831 | 0.0323 | 0.202 |
| HNB-hist-T\|H5+S | 0.0522 | 0.43–1.26 | 0.797 | 0.1369 | 0.728 |
| MLP weighted γ = 0.5, raw | 0.0270 | 0.71–1.12 | 0.910 | 0.0520 | 0.329 |
| MLP weighted γ = 0.5, prior-corrected | 0.0012 | 0.70–1.03 | 0.914 | 0.0001 | 0.028 |

**Findings.**
- **The flexible models are close to calibrated per class, but not perfectly.**
  - The bootstrap CIs (XGB\|H5+S+T, 200 match resamples) exclude slope 1 for several classes: Carry [1.07, 1.10],
    under-confident; 50/50 [0.90, 0.96], over-confident; Shot, Clearance, Dribble, Ball Recovery, Block and
    Dispossessed 1.00–1.05.
  - The effect sizes are small (classwise ECE ≤ 0.006).
- **Discrimination, not calibration, separates the models.**
  - The resolution term (Σ RES) rises from 0.18 (H1) to 0.26 (H5+S+T), while REL stays at about 0.0001.
  - AUC ranges by class from 0.78 (Pressure) to 0.97 (Shot) for XGB\|H5+S+T.
- **Decision calibration.** For argmax decisions, the mean p of the chosen class matches the precision of those
  decisions for most classes. The exceptions, Goal Keeper (0.45 vs 0.32) and Duel (0.43 vs 0.38), are
  over-confident when selected. This is consistent with a selection effect (the argmax picks rows where these
  classes are overestimated); it was not tested.
- **Conditional calibration given the current event** is good for the frequent current classes (gap ≤ 0.003) and
  worst for rare current classes (50/50: 0.039, 546 rows).
- **Weighting.** Raw re-weighted probabilities are miscalibrated in every respect (classwise ECE ×27, conditional
  gap 0.33). Prior correction restores calibration, but its slope range is wider (0.70–1.03), and its AUC and
  resolution are slightly lower, so weighting slightly damages discrimination.

**Conclusion on the class-imbalance question, refined.** For the discriminative models, the probabilities are
close to calibrated per class and conditionally on the current event. They discriminate the minority classes
moderately to well (AUC 0.87–0.97 for most infrequent classes). The Pass/Carry dominance of the decisions is
therefore not caused by miscalibrated or biased probabilities. It arises from the argmax rule on a skewed
conditional distribution (F1), plus limited separability for some classes (Pressure AUC 0.78; 50/50 and
Interception rarely ranked high).

## Addendum — consolidation phase (2026-12-29); supersedes the F4 Gaussian rows above

- **Storage defect X3 fixed.**
  - F4 V1–V3 were re-run with float64 storage into `data/interim/experiment11/f4_nb_f64/`. Every fold NLL is
    identical to the float64 metadata of the first run (Δ = 0.0). There are no true-class zeros.
  - The evaluation is versioned in `../phase2_v2/`; `phase2/` (v1) is preserved.
  - The Gaussian cells now have bootstrap CIs:
    - V1 gauss −0.154 [−0.157, −0.151], V2 −0.457, V3 −1.471 [−1.502, −1.444];
    - with temperature: −0.016, −0.046, −0.202.
- **The open question of F8 #1 is answered by NB-joint** (η_H and η_S selected jointly by nested inner CV:
  η_H = 0.5, η_S = 0.1 in every fold, both interior).
  - Spatial evidence helps NB raw (−0.0429 [−0.0438, −0.0418] vs NB-η) and with temperature (−0.0419).
  - NB-joint-T (1.1571) is statistically indistinguishable from NB\|H1 (1.1585): −0.0014 [−0.0035, +0.0008].
