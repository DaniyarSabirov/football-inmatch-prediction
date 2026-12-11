# Research questions — experiment 8 (registered 2026-12-08, before any spatial model was evaluated)

**Primary question.** Does spatial information available at the current event improve probabilistic
prediction of the next event beyond event-history-only baselines? Formally, for history windows
w ∈ {1, 2, 5}, compare

- P(e_{t+1} = k | H_w), the history-only baseline, with
- P(e_{t+1} = k | H_w, s_t), the same model family with the spatial vector added,

on the identical 690,147 canonical rows (task `actions15_360current_v1`, Tier B, 5 match-grouped
outer folds), using strict out-of-fold log loss.

## Confirmatory comparisons (Holm-corrected, family-wise α = 0.05)

| ID | Comparison | Families |
|---|---|---|
| C1 | H1 vs H1+S-GEO | XGBoost (primary), MLR |
| C2 | H2 vs H2+S-GEO | XGBoost (primary), MLR |
| C3 | H5 vs H5+S-GEO | XGBoost (primary), MLR |

Δ_spatial = L(history-only) − L(history + spatial). Positive values mean the spatial model has the
lower log loss.

## Descriptive / secondary questions (unadjusted 95 % intervals)

| ID | Question | Configurations |
|---|---|---|
| D1 | Contribution of each geometry group on top of the current event | H1 vs H1+S-ACTOR / S-LOCAL / S-DIRECTIONAL / S-SHAPE |
| D2 | Visibility-only control: does camera / coverage information alone help? | H1 vs H1+S-VIS, H5 vs H5+S-VIS |
| D3 | Geometry vs geometry + visibility | H5+S-GEO vs H5+S-GEO+S-VIS |
| D4 | Does spatial information substitute for event history? | S-GEO alone vs H1, H2, H5; how Δ_spatial changes from H1 to H5 |
| D5 | Which classes benefit? | per-class log-loss contribution and AP, history-only vs spatial |
| D6 | Robustness to the tuning protocol | tuning-sensitivity arms (XGB 3 candidates; MLR C ∈ {1, 10, 100}) for H5 and H5+S-GEO |
| D7 | Interpretation | grouped permutation importance, MLR coefficients, TreeSHAP on a development sample |

## Exploratory, labelled as such

| ID | Question |
|---|---|
| E1 | Leave-one-group-out ablations of H5+S-GEO+S-VIS (if computationally feasible) |
| E2 | Goalkeeper sensitivity (opponent features without goalkeepers) |
| E3 | Complete-case subset: rows whose snapshot orientation is resolved at prediction time; all models re-scored on that same subset |

## Hypotheses

These are expectations, not results.
- Spatial information should help most when the history is short (H1), and partly substitute for
  history.
- S-ACTOR (pitch location) should carry much of the gain for classes tied to field position: Shot,
  Clearance, Goal Keeper.
- Local opponent proximity (S-LOCAL) should help pressure-related classes: Pressure, Dispossessed,
  Duel, Ball Recovery.
- S-VIS alone may carry a small amount of signal through camera behaviour, which is why it is kept
  separate.

## What is not claimed

- Predictive associations are not causal effects.
- "Visible" geometry is partial: the visible subset of players inside the camera footprint, not the
  team.
