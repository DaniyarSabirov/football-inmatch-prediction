# Experiment 10: completed decision log

**Source.** `reports/pre_experiment10_methodology_review_2026-12-15/decision_log.md`.
**Approval.** The researcher approved every recommended option on 2026-12-15 (approval message, Section 1).
**Implementation column.** Shows how and where each decision was implemented.

## Notation and documentation

| ID | Approved decision | Implementation |
|---|---|---|
| D-N1 | Adopt the notation standard, keeping the protocol symbols (E_t, c, K, w) and adding τ, Δτ, 𝐬, 𝐭, 𝐠 | `docs/mathematical_notation_standard.md` (new) |
| D-N2 | Create the three docs | `docs/mathematical_notation_standard.md`, `docs/model_and_feature_terminology.md`, `docs/notation_migration_map.md` (new; proposal text adapted to the implemented `temporal_v1` column names) |
| D-N3 | Progress report v1.1 plus errata; historical files untouched | `docs/errata_2026-12-15.md` (new); `reports/progress_2026_12_15/Bachelor_Thesis_Progress_Report_2026-12-15_v1.1.{tex,pdf}` (new; wording corrections A–F and the terminology change only; v1.0 preserved) |
| D-N4 | Add notation rules to `CLAUDE.local.md` | New section "Notation and terminology" (local, git-ignored file); `T^(h)` written as `T^(5)`, plus the missing-versus-zero and annotation-convention rules |

## Experiment 10 design

| ID | Approved decision | Implementation |
|---|---|---|
| D-E1 | Keep `actions15_360current_v1`; feature-set version `temporal_v1` | Registration `task_version`, `feature_set_version` |
| D-E2 | S = S-GEO (40 columns) | Registration `configurations` |
| D-E3 | Design B (aligned T_w) primary; design C (T^(5)) XGB probe | `features.temporal_columns(window, design)` |
| D-E4 | T-CLOCK + T-GAP primary; T-TEMPO exploratory; T-POSS excluded | Registration `features.groups`, `excluded` |
| D-E5 | Gaps between canonical observations of the same sequence | `features.sequence_features`; tests 11–12 |
| D-E6 | log(1 + Δτ/1 s) plus zero indicator | `TAU0_SECONDS = 1.0`; `t_gap_lag{i}_{log,zero}` |
| D-E7 | MLR, XGB, MLP, LSTM; T-MARKOV exploratory | Worker families (T-MARKOV: 10C only) |
| D-E8 | Fixed incumbent hyperparameters | Exp 8/9 fold functions imported unchanged |
| D-E9 | Reuse stored baselines after reproduction checks | Gates 1 and 3 (`tests/gate1_*`, `tests/gate3_*`) |
| D-E10 | 8 confirmatory comparisons, Holm | Registration `evaluation`; Holm only after 10C |
| D-E11 | δ = 0.002 nats; sensitivity 0.001 / 0.005 / 0.010 | `evaluate_pilot.py` |
| D-E12 | 10A plus the 10B pilot only | Stop after the pilot; 10C (180 fold tasks) needs approval |
| D-E13 | Match context (G-SCORE) is a separate experiment | Not implemented |
| D-E14 | No final-test evaluation | `assert_no_final_test` before any timestamp load; gate 1 check |

## Operations

| ID | Approved decision | Implementation |
|---|---|---|
| D-O1 | Store OOF probabilities and meta only | Checkpoints hold `proba.npy`, `row_id.npy`, `meta.json`; no booster or torch state |
| D-O2 | At most 2 workers | Two background workers; one family per process |
| D-O3 | No commits or pushes | Nothing committed or pushed |

## Amendments made before training

All amendments were made before any temporal model was trained.

1. The LSTM uses late fusion instead of per-step gaps (registration `families.LSTM.amendment_before_training`).
2. The MLR solver is pinned to the stored-baseline solver (L-BFGS).
3. The reproduction tolerances were registered.
4. The neural seed comparison rule was clarified (`concern_resolutions.md` §8; it affects 10C only).
