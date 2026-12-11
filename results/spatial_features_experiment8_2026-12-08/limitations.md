# Limitations (experiment 8)

## Data and features

1. **Visible subset only.** A 360 freeze frame contains only the players inside the camera view.
   Every count, distance and shape statistic describes the *visible* subset.
   - Median visible area: 28 % of the pitch.
   - "0 opponents within 10 m" can mean that none was there, or that none was visible.
   - S-VIS gives the models the information to tell these apart, but it cannot recover unseen
     players.
2. **Annotated location as the reference point.** a_t is StatsBomb's annotated event location, not a
   measured player position.
   - It coincides with the freeze-frame actor point on 97.3 % of rows (98.7 % within 1 SB).
   - For 1,882 rows the snapshot was borrowed from the opponent's simultaneous event, so the
     "actor" flag marks an opponent.
3. **Nominal metres.** The transform x · 105/120, y · 68/80 assumes a 105 × 68 m pitch. Real pitches
   vary (about 100–110 × 64–75 m), so absolute distances carry a few percent of scale error. Ratios
   and counts are affected less.
4. **Causal corrections are heuristics.**
   - The causal orientation and team-identity rules are validated in earlier project work, but they
     are not ground truth.
   - 37 rows remain orientation-unresolved; their freeze-frame features are missing.
   - 3,484 rows contain at least one identity-unresolved point.
   - A snapshot that is a copy of a *later* event's snapshot cannot be recognised as a copy at
     prediction time (the price of causality).
5. **Goalkeepers in the player sets.**
   - Opponent goalkeepers count as opponents in the primary features.
   - The exploratory goalkeeper-excluded variant (E2) covers S-LOCAL only.
   - `mean_distance_3_nearest_opponents` has no goalkeeper-excluded version.
6. **Feature design is ours.** The 50 features are a reasonable, pre-registered set, not an
   exhaustive one. Richer representations could extract more signal: pitch control, player
   velocities (not available in 360 data), or learned set encoders.

## Modelling and tuning

7. **Reduced tuning.** Experiment 5's 20-candidate search for every configuration was infeasible
   (more than 300 h), so tuning is reduced.
   - **XGBoost:** one fixed tree configuration with tuned rounds.
   - **MLR:** a fixed C = 10.
   - **Sensitivity:** the tuning-sensitivity arm (three XGBoost candidates, three values of C) on H5
     and H5+S-GEO indicates how much this matters.
   - **Scope of claims:** absolute log losses may be slightly above fully tuned values. The
     comparisons of interest are within a family under identical tuning.
8. **Early-stopping amendment (XGBoost).**
   - Patience resets only on improvements greater than 10⁻⁵ nats, a computational amendment made
     before any outer prediction.
   - For the history-only H1 and H2 the selected rounds equal the last trained round. The inner curve
     was still falling, by less than 10⁻⁵ nats per 50 rounds. The forgone improvement is of that
     order.
9. **MLR optimisation tolerance.**
   - Four of five MLR-H1+S-GEO folds stopped at max-abs gradient 1.0–1.9·10⁻⁶, above the registered
     10⁻⁶. They are kept and flagged, as the registered protocol requires.
   - An exact Newton polish changes their validation log loss by at most 10⁻⁶ nats
     (`tables/mlr_solver_validation.csv`).
   - Later MLR fits use the Newton polish (code_changes.md §5).
10. **Linear MLR.** MLR adds spatial terms linearly on the log-odds scale, with linear terms of
    standardised variables. Non-linear effects (for example of distance to goal) are only captured
    as far as several related features approximate them.

## Statistics

11. **Bootstrap scope.** The match bootstrap treats the 304 matches as exchangeable. It ignores:
    - competition and season structure;
    - the dependence between folds;
    - the uncertainty of the hyperparameter choice.

    Intervals are therefore somewhat optimistic. Very small differences (< 10⁻³ nats) should not be
    over-interpreted even when their interval excludes 0.
12. **Multiple comparisons.** Only C1–C3 are confirmatory (Holm). The many descriptive comparisons
    use unadjusted intervals.
13. **Population.** These are development matches only (Tier B: the competitions with 360 data).
    - The final test set was not used, so all numbers are cross-validated development estimates.
    - Generalisation to other competitions or seasons is not shown.
14. **Associations, not causes.** Interpretation tools (permutation importance, coefficients,
    TreeSHAP) describe the fitted models.
    - Correlated features share credit: S-LOCAL and S-DIRECTIONAL, for example, overlap heavily.
    - Group-level conclusions are more robust than single-feature conclusions.
