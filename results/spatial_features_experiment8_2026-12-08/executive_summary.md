# Executive summary: experiment 8 (StatsBomb 360 spatial features)

**Task:** `actions15_360current_v1` (canonical, unchanged).
- 690,147 rows; 304 Tier B development matches; 5 match-grouped outer folds; 15 classes.
- The 83 final-test matches were not accessed.

**Question.** Does P(e_{t+1} | H_w, s_t) beat P(e_{t+1} | H_w)? Here s_t is a 50-dimensional vector of
causal spatial features of the current event's 360 snapshot: actor location, local pressure,
directional geometry, visible team shape and camera coverage.

**Comparison design.**
- The two models are compared on the same rows, under the same tuning protocol and within the same
  model family.
- Primary metric: strict out-of-fold log loss (nats).
- Uncertainty: paired match-level bootstrap (1,000 replicates, seed 7), with Holm correction over
  the three confirmatory comparisons per family.

## Verdict

**Spatial information substantially improves next-event prediction beyond event history, for every
history window and both model families.** All six confirmatory comparisons give large, precisely
estimated gains (Holm-adjusted p < 0.001), and every one of the 304 matches improves.

| Confirmatory | XGBoost Δ_spatial (95 % CI) | relative | MLR Δ_spatial (95 % CI) | relative |
|---|---|---|---|---|
| C1 H1 → H1+S-GEO | **+0.1567** (0.1544, 0.1591) | 13.5 % | **+0.0966** (0.0950, 0.0982) | 8.3 % |
| C2 H2 → H2+S-GEO | **+0.1238** (0.1220, 0.1257) | 11.6 % | **+0.0818** (0.0803, 0.0831) | 7.4 % |
| C3 H5 → H5+S-GEO | **+0.1136** (0.1119, 0.1153) | 10.8 % | **+0.0760** (0.0746, 0.0772) | 6.9 % |

Δ_spatial = L(history only) − L(history + spatial); positive values favour spatial.

Strict log loss of the models:

| Model | XGBoost | MLR |
|---|---|---|
| H1 | 1.1586 | 1.1585 |
| H1+S-GEO | 1.0020 | 1.0619 |
| H5 | 1.0523 | 1.1030 |
| H5+S-GEO | 0.9387 | 1.0270 |

No model assigns zero probability to an observed event.

## Main findings

1. **Spatial information is complementary to history, not a substitute.**
   - S-GEO alone is far worse than any history model (XGB 1.379; −0.22 nats vs H1).
   - The gain from space shrinks only modestly as history grows: XGB +0.157 → +0.114 from H1 to H5.
   - H1+S-GEO (1.002) beats H5 (1.052) by 0.050 nats. One event plus its snapshot carries more
     information than five events without it.
2. **XGBoost uses spatial information much better than additive MLR**: +0.114 vs +0.076 at H5.
   - With spatial features, XGBoost beats MLR by 0.06–0.09 nats.
   - Without them the two families are nearly equal (H1: MLR better by 0.0001; H5: XGB better by
     0.051, the history-interaction effect already known from experiments 5–6).
   - The spatial signal is therefore largely non-linear and interaction-driven.
3. **Every geometry group helps on its own.** Gains on top of H1 (XGB):

   | Group | Gain (nats) |
   |---|---|
   | S-SHAPE | +0.114 |
   | S-DIRECTIONAL | +0.101 |
   | S-LOCAL | +0.097 |
   | S-ACTOR | +0.066 |

   - The groups overlap: together they give +0.157, much less than the sum.
   - Grouped permutation importance in the full model ranks S-LOCAL (0.090) ≈ S-ACTOR (0.078) >
     S-SHAPE (0.045) > S-DIRECTIONAL (0.027).
   - TreeSHAP and the MLR coefficients agree on the leading features: distance to goal, longitudinal
     position (actor_x and the visible centroids), and nearest-opponent distance.
4. **Camera coverage (S-VIS) is informative alone but redundant once geometry is present.**
   - Alone it gives H1 +0.056 (XGB). It acts as a proxy for field position and congestion.
   - Added to H5+S-GEO it gives +0.00001 (XGB; CI −0.00025 to +0.00030) and +0.0008 (MLR).
5. **Which next events benefit** (per-class log-loss contribution, XGB, H5 → H5+S-GEO):
   - The contribution falls most for Pressure (by 0.0215), Shot (0.0189), Pass (0.0181), Clearance
     (0.0129) and Carry (0.0112).
   - 14 of 15 classes improve under XGB (50/50: −0.0001) and 15 of 15 under MLR.
   - Shot AP rises from 0.077 to 0.422, macro-F1 from 0.133 to 0.232, and accuracy from 0.667 to
     0.682.
6. **The gain is not an artefact of simultaneous events.**
   - Rows whose next event is > 3 s later still gain +0.11 nats (XGB, H1).
   - Rows not annotated as related to the next event gain +0.10.
   - Related (contested) pairs gain about twice as much.
7. **Calibration stays good.**
   - XGBoost top-class ECE ≤ 0.006 for all models.
   - Spatial features improve the calibration of MLR-H5 (0.031 → 0.010).

## Robustness

| Check | Result |
|---|---|
| Tuning-sensitivity arm, XGB (nested selection over 3 candidates) | Δ_spatial(H5) = **+0.1130** (0.1113, 0.1146), vs +0.1136 under the primary protocol. Tuned H5 = 1.0517, slightly below experiment 5's 1.0519. H5 selects θ_B (experiment 5's H5 winner) in 5/5 folds; H5+S-GEO keeps θ_A in 4/5 folds. No candidate reached the round cap |
| Tuning-sensitivity arm, MLR (C ∈ {1, 10, 100}) | Δ_spatial(H5) = **+0.0760** (0.0747, 0.0772), vs +0.0759 under the primary protocol. Selected C: H5 {10, 1, 1, 1, 10}, H5+S-GEO 1 in 5/5 folds; inner differences between the C values ≤ 2·10⁻⁴ nats. 1 of 10 refits was flagged (gradient 1.7·10⁻⁶) |
| Complete-case subset (E3, 690,110 rows with a resolved snapshot orientation) | C1–C3 change by ≤ 0.00015 nats |
| MLR optimisation | 9 L-BFGS folds stopped at gradient 1–6·10⁻⁶ (criterion 10⁻⁶); a Newton polish changes C1 and C3 by ≤ 2·10⁻⁶ nats |
| Matched vs historical baselines | MLR within 2·10⁻⁵ nats; XGB 1–4·10⁻⁴ nats above experiment 5's fully tuned models |
| Independent audits | features 99.998 % agreement (differences ≤ 2·10⁻⁸); metrics and bootstrap reproduced (PASS) |
| Fold consistency | Δ > 0 in each of the 5 outer folds for C1–C3, both families (fold Δ between 0.0752 and 0.1589; `figures/results_fold_consistency.png`) |
| Leave-one-group-out of H5+S-GEO+S-VIS (E1, XGB, exploratory) | Removing a group costs: S-LOCAL 0.0081, S-ACTOR 0.0042, S-DIRECTIONAL 0.0036, S-SHAPE 0.0023, S-VIS 0.0000 (CI −0.0003 to +0.0003). Every geometry group carries unique information; camera coverage is fully redundant |
| Goalkeeper sensitivity (E2, XGB, exploratory) | Excluding opponent goalkeepers from S-LOCAL is 0.0012 nats worse (0.0010, 0.0013). Keeping them, as registered, is the better choice |

## What is not claimed

- These are development cross-validation estimates, not final-test estimates.
- The results are predictive associations, not causal effects.
- "Visible" features describe the camera's subset of players.
- Hyperparameter tuning was reduced relative to experiment 5, so absolute log losses are slightly
  pessimistic. The within-family comparisons are matched.

See `limitations.md`, `experimental_protocol.md`, `audit/independent_audit.md` and
`report/experiment8_report.pdf`.
