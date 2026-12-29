# Experiment 11 follow-up (2026-12-29)

Analyses of existing development OOF predictions (task `actions15_360current_v1`). No training, no final-test data.
All results are exploratory; intervals are paired match-level bootstrap (B = 1000, seed 7), unadjusted for multiplicity.

| File | Content |
|---|---|
| `supervisor_summary.pdf` / `.tex` | meeting summary |
| `examples_r0_r1.md` | 37 real situations, all 15 actual classes (8 class-outcome combinations do not occur) |
| `tables/xgb_vs_mlp_paired.csv`, `xgb_vs_mlp_ap_per_class.csv` | XGB vs MLP on H5+S+T, 3 MLP seeds, pooled and per fold |
| `tables/r1_vs_r4_*.csv` | R1 vs R4: metrics (14 cells, pooled and per fold), per class, complexity |
| `tables/r0_r1_*.csv`, `examples_r0_r1.csv` | outcome counts, switches, examples with event ids |
| `tables/fifty_fifty_*.csv` | 50/50 discrimination |
| `tables/clipping_conventions.csv` | clipped log loss under both limits |
| `superseded_text/` | originals of the files whose wording was corrected (errata X4-X9; X10 is described in the errata only) |
| `logs/` | run and test logs (local, not published) |

Reproduce: `python scripts/experiment11/followup_analysis.py` (parts can run in parallel, about one minute each), then
`python scripts/experiment11/followup_summary_tables.py`.
Checks: the rebuilt R0 / R1 / R4 decisions equal `f1_per_class.csv` exactly (predicted counts and true positives, 14 cells);
the log-loss comparison reproduces table A7 of the 2026-12-16 report; tests in `tests/test_experiment11_followup.py`.
