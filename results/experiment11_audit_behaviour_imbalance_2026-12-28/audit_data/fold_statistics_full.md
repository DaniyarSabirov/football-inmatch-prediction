# Exact cross-validation statistics (all partitions used in experiment 11)

Rows = canonical evaluation rows (current event with a usable 360 snapshot). Class shares in %. Full counts for all 15 classes: `fold_statistics_full.csv`.

| partition | outer fold | part | detail | matches | rows | Pass | Carry | Pressure | Ball Rec. | other 11 classes |
|---|---|---|---|---|---|---|---|---|---|---|
| outer | 0 | training |  | 244 | 552,724 | 40.21 | 33.05 | 12.32 | 3.83 | 10.59 |
| outer | 0 | validation |  | 60 | 137,423 | 40.07 | 32.80 | 12.66 | 3.92 | 10.55 |
| inner | 0 | inner training | held = fold 1 | 183 | 414,899 | 40.10 | 33.00 | 12.52 | 3.83 | 10.56 |
| inner | 0 | inner held-out | held = fold 1 | 61 | 137,825 | 40.57 | 33.19 | 11.73 | 3.85 | 10.67 |
| inner | 0 | inner training | held = fold 2 | 183 | 413,672 | 40.29 | 33.09 | 12.16 | 3.84 | 10.62 |
| inner | 0 | inner held-out | held = fold 2 | 61 | 139,052 | 39.98 | 32.91 | 12.82 | 3.82 | 10.48 |
| inner | 0 | inner training | held = fold 3 | 183 | 415,034 | 40.25 | 33.05 | 12.32 | 3.83 | 10.56 |
| inner | 0 | inner held-out | held = fold 3 | 61 | 137,690 | 40.11 | 33.05 | 12.34 | 3.83 | 10.66 |
| inner | 0 | inner training | held = fold 4 | 183 | 414,567 | 40.22 | 33.05 | 12.30 | 3.83 | 10.60 |
| inner | 0 | inner held-out | held = fold 4 | 61 | 138,157 | 40.20 | 33.04 | 12.39 | 3.83 | 10.53 |
| neural | 0 | fit |  | 220 | 500,172 | 40.24 | 33.06 | 12.31 | 3.82 | 10.57 |
| neural | 0 | early stopping |  | 24 | 52,552 | 40.02 | 32.89 | 12.40 | 3.97 | 10.73 |
| outer | 1 | training |  | 243 | 552,322 | 40.09 | 32.95 | 12.55 | 3.85 | 10.56 |
| outer | 1 | validation |  | 61 | 137,825 | 40.57 | 33.19 | 11.73 | 3.85 | 10.67 |
| inner | 1 | inner training | held = fold 0 | 183 | 414,899 | 40.10 | 33.00 | 12.52 | 3.83 | 10.56 |
| inner | 1 | inner held-out | held = fold 0 | 60 | 137,423 | 40.07 | 32.80 | 12.66 | 3.92 | 10.55 |
| inner | 1 | inner training | held = fold 2 | 182 | 413,270 | 40.13 | 32.96 | 12.47 | 3.86 | 10.58 |
| inner | 1 | inner held-out | held = fold 2 | 61 | 139,052 | 39.98 | 32.91 | 12.82 | 3.82 | 10.48 |
| inner | 1 | inner training | held = fold 3 | 182 | 414,632 | 40.08 | 32.92 | 12.63 | 3.85 | 10.52 |
| inner | 1 | inner held-out | held = fold 3 | 61 | 137,690 | 40.11 | 33.05 | 12.34 | 3.83 | 10.66 |
| inner | 1 | inner training | held = fold 4 | 182 | 414,165 | 40.05 | 32.92 | 12.61 | 3.86 | 10.56 |
| inner | 1 | inner held-out | held = fold 4 | 61 | 138,157 | 40.20 | 33.04 | 12.39 | 3.83 | 10.53 |
| neural | 1 | fit |  | 219 | 497,462 | 40.07 | 32.89 | 12.61 | 3.86 | 10.57 |
| neural | 1 | early stopping |  | 24 | 54,860 | 40.26 | 33.53 | 12.05 | 3.73 | 10.43 |
| outer | 2 | training |  | 243 | 551,095 | 40.24 | 33.02 | 12.28 | 3.86 | 10.60 |
| outer | 2 | validation |  | 61 | 139,052 | 39.98 | 32.91 | 12.82 | 3.82 | 10.48 |
| inner | 2 | inner training | held = fold 0 | 183 | 413,672 | 40.29 | 33.09 | 12.16 | 3.84 | 10.62 |
| inner | 2 | inner held-out | held = fold 0 | 60 | 137,423 | 40.07 | 32.80 | 12.66 | 3.92 | 10.55 |
| inner | 2 | inner training | held = fold 1 | 182 | 413,270 | 40.13 | 32.96 | 12.47 | 3.86 | 10.58 |
| inner | 2 | inner held-out | held = fold 1 | 61 | 137,825 | 40.57 | 33.19 | 11.73 | 3.85 | 10.67 |
| inner | 2 | inner training | held = fold 3 | 182 | 413,405 | 40.28 | 33.01 | 12.26 | 3.86 | 10.59 |
| inner | 2 | inner held-out | held = fold 3 | 61 | 137,690 | 40.11 | 33.05 | 12.34 | 3.83 | 10.66 |
| inner | 2 | inner training | held = fold 4 | 182 | 412,938 | 40.25 | 33.01 | 12.24 | 3.87 | 10.63 |
| inner | 2 | inner held-out | held = fold 4 | 61 | 138,157 | 40.20 | 33.04 | 12.39 | 3.83 | 10.53 |
| neural | 2 | fit |  | 219 | 496,378 | 40.26 | 33.02 | 12.28 | 3.84 | 10.59 |
| neural | 2 | early stopping |  | 24 | 54,717 | 40.03 | 33.00 | 12.29 | 3.98 | 10.71 |
| outer | 3 | training |  | 243 | 552,457 | 40.20 | 32.98 | 12.40 | 3.85 | 10.56 |
| outer | 3 | validation |  | 61 | 137,690 | 40.11 | 33.05 | 12.34 | 3.83 | 10.66 |
| inner | 3 | inner training | held = fold 0 | 183 | 415,034 | 40.25 | 33.05 | 12.32 | 3.83 | 10.56 |
| inner | 3 | inner held-out | held = fold 0 | 60 | 137,423 | 40.07 | 32.80 | 12.66 | 3.92 | 10.55 |
| inner | 3 | inner training | held = fold 1 | 182 | 414,632 | 40.08 | 32.92 | 12.63 | 3.85 | 10.52 |
| inner | 3 | inner held-out | held = fold 1 | 61 | 137,825 | 40.57 | 33.19 | 11.73 | 3.85 | 10.67 |
| inner | 3 | inner training | held = fold 2 | 182 | 413,405 | 40.28 | 33.01 | 12.26 | 3.86 | 10.59 |
| inner | 3 | inner held-out | held = fold 2 | 61 | 139,052 | 39.98 | 32.91 | 12.82 | 3.82 | 10.48 |
| inner | 3 | inner training | held = fold 4 | 182 | 414,300 | 40.20 | 32.97 | 12.40 | 3.86 | 10.57 |
| inner | 3 | inner held-out | held = fold 4 | 61 | 138,157 | 40.20 | 33.04 | 12.39 | 3.83 | 10.53 |
| neural | 3 | fit |  | 219 | 495,863 | 40.15 | 32.93 | 12.38 | 3.89 | 10.66 |
| neural | 3 | early stopping |  | 24 | 56,594 | 40.63 | 33.51 | 12.62 | 3.55 | 9.69 |
| outer | 4 | training |  | 243 | 551,990 | 40.18 | 32.99 | 12.39 | 3.85 | 10.59 |
| outer | 4 | validation |  | 61 | 138,157 | 40.20 | 33.04 | 12.39 | 3.83 | 10.53 |
| inner | 4 | inner training | held = fold 0 | 183 | 414,567 | 40.22 | 33.05 | 12.30 | 3.83 | 10.60 |
| inner | 4 | inner held-out | held = fold 0 | 60 | 137,423 | 40.07 | 32.80 | 12.66 | 3.92 | 10.55 |
| inner | 4 | inner training | held = fold 1 | 182 | 414,165 | 40.05 | 32.92 | 12.61 | 3.86 | 10.56 |
| inner | 4 | inner held-out | held = fold 1 | 61 | 137,825 | 40.57 | 33.19 | 11.73 | 3.85 | 10.67 |
| inner | 4 | inner training | held = fold 2 | 182 | 412,938 | 40.25 | 33.01 | 12.24 | 3.87 | 10.63 |
| inner | 4 | inner held-out | held = fold 2 | 61 | 139,052 | 39.98 | 32.91 | 12.82 | 3.82 | 10.48 |
| inner | 4 | inner training | held = fold 3 | 182 | 414,300 | 40.20 | 32.97 | 12.40 | 3.86 | 10.57 |
| inner | 4 | inner held-out | held = fold 3 | 61 | 137,690 | 40.11 | 33.05 | 12.34 | 3.83 | 10.66 |
| neural | 4 | fit |  | 219 | 498,034 | 40.26 | 32.99 | 12.31 | 3.85 | 10.59 |
| neural | 4 | early stopping |  | 24 | 53,956 | 39.46 | 32.97 | 13.14 | 3.85 | 10.58 |

**Overlap checks** (all must be 0: train ∩ validation matches; inner train ∩ inner held, and inner sets ∩ outer validation; fit ∩ stop, and fit/stop ∩ outer validation):

- outer, outer fold 0: 0
- inner held 1, outer fold 0: 0
- inner held 2, outer fold 0: 0
- inner held 3, outer fold 0: 0
- inner held 4, outer fold 0: 0
- neural fit/stop, outer fold 0: 0
- outer, outer fold 1: 0
- inner held 0, outer fold 1: 0
- inner held 2, outer fold 1: 0
- inner held 3, outer fold 1: 0
- inner held 4, outer fold 1: 0
- neural fit/stop, outer fold 1: 0
- outer, outer fold 2: 0
- inner held 0, outer fold 2: 0
- inner held 1, outer fold 2: 0
- inner held 3, outer fold 2: 0
- inner held 4, outer fold 2: 0
- neural fit/stop, outer fold 2: 0
- outer, outer fold 3: 0
- inner held 0, outer fold 3: 0
- inner held 1, outer fold 3: 0
- inner held 2, outer fold 3: 0
- inner held 4, outer fold 3: 0
- neural fit/stop, outer fold 3: 0
- outer, outer fold 4: 0
- inner held 0, outer fold 4: 0
- inner held 1, outer fold 4: 0
- inner held 2, outer fold 4: 0
- inner held 3, outer fold 4: 0
- neural fit/stop, outer fold 4: 0

All overlaps zero: **True**. Smallest class count in any training partition: 307 (class 50/50).