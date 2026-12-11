# Coordinate-system and snapshot audit (experiment 8)

Sources:
- `scripts/spatial_experiment8/coordinate_audit.py`: 40 seeded Tier B matches (92,037 rows), all
  7,402 Shot rows;
- `scripts/spatial_experiment8/feature_quality_report.py`: all 690,147 rows;
- the earlier project research in `docs/final_statsbomb_360_orientation_research.md` and
  `docs/ml_dataset_identity_and_orientation.md`.

Measured numbers are in `tables/coordinate_audit_results.md` and `tables/quality_counts.csv`.

## 1. Coordinate ranges and units

| Quantity | Measured (sample, SB units) | Conclusion |
|---|---|---|
| Event `location` x | 0.4 … 120.0 | 120 × 80 grid; 1 of 690,147 canonical locations lies outside [0,120]×[0,80] |
| Event `location` y | 0.1 … 80.0 | |
| Freeze-frame x | −7.1 … 127.6 | players outside the lines occur (11.7 % of rows have ≥ 1 such point); kept as recorded |
| Freeze-frame y | −9.6 … 112.9 | one extreme outlier (y ≈ 113) kept and counted, not repaired |
| visible_area x, y | 0 … 120, 0 … 80 | polygons are clipped to the pitch by StatsBomb. No vertex lies outside it, and all 690,110 polygons with a resolved orientation are simple |

**Units.** The grid is a fixed nominal rectangle (SB "yards"), not metres.
- Experiment 8 declares the nominal transform x·105/120, y·68/80 (`mathematical_foundation.md` §2).
- Every point, the goal posts and every polygon vertex are transformed before any distance, angle
  or area is computed.

## 2. Orientation and attacking direction

**Event frame.** The StatsBomb event frame is team-relative: the acting team attacks toward
x = 120 in every period. This was verified independently in the actor-team frame built by
experiment 8 (causal orientation + causal identity). Goalkeepers that are not the actor:

| Keeper | Period 1 | Period 2 | Period 3 | Period 4 |
|---|---|---|---|---|
| actor's own team, share at x < 60 SB | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| opponent, share at x < 60 SB | 0.0005 | 0.0000 | 0.0000 | 0.0000 |

- **Defensive actions:** the result is the same for Pressure, Duel, Interception, Block, Clearance,
  Ball Recovery, Goal Keeper, Foul Committed and 50/50. The own keeper is at x < 60 in 1.0000 of
  5,460 observations and the opponent keeper in 0.0007 of 3,016.
- **Frame relative to the actor:** the frame is therefore relative to the ACTOR's team, also when
  the actor's team is defending. It is not relative to the possession team.
- **Shots:** current Shot rows lie in the attacked half (x > 52.5 m) in 0.9991 / 0.9985 / 1.0000 /
  0.9880 of rows in periods 1–4. The few exceptions are long-range or mis-located shots.

## 3. Actor identity and event location vs freeze-frame actor

| Quantity | Rows | Share |
|---|---:|---:|
| actor flag on a point resolved to the actor's team | 687,779 | 0.99659 |
| actor flag on an opponent (snapshot borrowed from the other team's event) | 1,882 | 0.00273 |
| actor flag on an identity-unresolved point | 448 | 0.00065 |
| exactly 1 actor flag / 2 flags / 0 flags | 690,092 / 17 / 1 | |
| actor-flag point within 0.001 SB of the event location | | 0.97297 |
| … within 1 SB | | 0.98735 |
| … more than 5 SB away | 156 | 0.00023 |

**Reference point.** The annotated event location is used as a_t.
- It requires no snapshot orientation.
- It coincides with the oriented actor point on 97.3 % of rows, and within 1 SB on 98.7 %.
- It is in the actor team's frame by specification.

**Problem-A rotations.** In 2,418 sampled ROTATED_180 snapshots, the median actor-to-location
distance is 72.8 SB before the causal rotation and 0.92 SB after it.
- The polygon was rotated together with the points in 100 % of them.
- Residual offsets of about 1 SB are typical of snapshots borrowed from the contest partner's event,
  whose actor stands next to, not on, the current actor.

## 4. Goalkeeper identity

- **Counts:** 437,045 rows have no visible goalkeeper, 253,052 have exactly one and 13 have two or
  more. The rows with several flags are counted, not repaired.
- **Sets:** goalkeepers are kept in T_t / O_t (primary).
- **Sensitivity columns:** `*_excl_gk` columns allow a sensitivity check.

## 5. Visible-area polygons

- **Validity:** polygons are present on every canonical row. Each has 5–7+ vertices, lies within
  the pitch rectangle, and is simple on every row with a resolved orientation.
- **Unresolved orientation:** the 37 orientation-unresolved rows have their polygon features set to
  NaN.
- **Same frame:** the polygon is in the same frame as the players, and rotations are applied to
  both.
- **Actor coverage:** the actor (event location) lies outside its own visible area on 0.03 % of rows.

## 6. Summary

- **Frame:** experiment 8 uses the actor-team attacking frame throughout. Players, goals and
  polygons are transformed consistently.
- **No blind flipping:** no snapshot is flipped blindly. A rotation happens only when the causal
  orientation resolver decides ROTATED_180 from the record itself or from earlier records.
- **Missing values:** when it cannot decide (37 rows, 0.005 %), the freeze-frame features are
  missing and flagged.
