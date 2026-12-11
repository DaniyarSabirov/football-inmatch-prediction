## Measured results (`scripts/spatial_experiment8/coordinate_audit.py`)

Sample: 40 Tier B matches (seed 20261208), 92,037 canonical rows; shots: all 7,402 canonical Shot rows.

**Raw coordinate ranges (StatsBomb units)**

| index | min | max |
|---|---|---|
| event_x | 0.400 | 120.000 |
| event_y | 0.100 | 80.000 |
| ff_x | -7.113 | 127.572 |
| ff_y | -9.555 | 112.937 |
| va_x | 0.000 | 120.000 |
| va_y | 0.000 | 80.000 |

**Goalkeepers in the actor-team frame (keeper not the actor; causal orientation and identity)**

| keeper_role | period | n | share_x_below_60 | median_x_sb |
|---|---|---|---|---|
| opponent | 1 | 8,335 | 0.0005 | 116.3433 |
| opponent | 2 | 8,453 | 0.0000 | 116.5119 |
| opponent | 3 | 71 | 0.0000 | 116.7953 |
| opponent | 4 | 100 | 0.0000 | 116.8851 |
| own team | 1 | 6,289 | 1.0000 | 4.3406 |
| own team | 2 | 6,265 | 1.0000 | 4.0612 |
| own team | 3 | 58 | 1.0000 | 7.8449 |
| own team | 4 | 63 | 1.0000 | 3.6331 |

| keeper_role | defensive_action | n | share_x_below_60 |
|---|---|---|---|
| opponent | False | 13,943 | 0.0001 |
| opponent | True | 3,016 | 0.0007 |
| own team | False | 7,215 | 1.0000 |
| own team | True | 5,460 | 1.0000 |

**Current Shot rows in the attacked half (x > 52.5 m), per period**

| period | n | share_in_attacked_half |
|---|---|---|
| 1 | 3,299 | 0.9991 |
| 2 | 3,961 | 0.9985 |
| 3 | 59 | 1.0000 |
| 4 | 83 | 0.9880 |

**Problem A rotations in the sample:** 2,418 rotated snapshots with an actor point; median actor-to-event-location distance before rotation 72.80 SB, after 0.9232 SB; polygon rotated together with the points in 1.0000 of them.
