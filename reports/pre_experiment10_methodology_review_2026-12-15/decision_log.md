# Decisions requiring researcher approval before Experiment 10

**Status:** every item is OPEN. Nothing below has been implemented. The default given is the reviewer's recommendation.

## Notation and documentation

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| D-N1 | Adopt the notation standard | (a) proposal as written (protocol symbols E_t/c/K kept, w kept, new τ/Δτ/𝐬/𝐭/𝐠); (b) ChatGPT's table (h, m, k, C_t, w_k, newest-first) | (a) |
| D-N2 | Create `docs/mathematical_notation_standard.md`, `docs/model_and_feature_terminology.md`, `docs/notation_migration_map.md` from the proposals | yes / no / edit first | yes, after review |
| D-N3 | How to handle the Issue A–F corrections | (a) new progress report v1.1 + `docs/errata_2026-12-15.md`, historical files untouched; (b) erratum only | (a) |
| D-N4 | Add the notation rules to `CLAUDE.local.md` (`proposed_claude_instructions_update.md`) | yes / no | yes |

## Experiment 10 design

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| D-E1 | Task version | keep `actions15_360current_v1` + feature-set version `temporal_v1` / new task_version | keep the task; rows, targets and protocol §5 are unchanged |
| D-E2 | Meaning of S | S-GEO / S-GEO+S-VIS | S-GEO |
| D-E3 | History design | A / **B (aligned)** / C | B primary + C probe (XGB) |
| D-E4 | Primary temporal set | T-CLOCK + T-GAP(w) / + T-TEMPO / + T-POSS | T-CLOCK + T-GAP(w); T-TEMPO exploratory only; T-POSS excluded |
| D-E5 | Gap population | canonical observations / raw records / 360-only | canonical observations |
| D-E6 | Transform | log(1 + Δτ/1 s) + zero indicator / raw seconds / bins | log + zero indicator (trees unaffected) |
| D-E7 | Families | MLR, XGB, MLP, LSTM (+ T-MARKOV exploratory); RF-mix extended only | as stated |
| D-E8 | Hyperparameters | fixed incumbent (Exp 8/9 primary) / re-tuned | fixed; tuning sensitivity in the extended plan |
| D-E9 | Baselines | reuse stored OOF predictions after a fold-0 reproduction check / retrain all | reuse + check |
| D-E10 | Confirmatory family | 8 tests (4 families × {Δ_T, Δ_{T\|S}} at H5), Holm | yes |
| D-E11 | Practical margin δ for equivalence statements | 0.001 / **0.002** / 0.005 nats | 0.002 (≈ S-VIS increment) |
| D-E12 | Plan | pilot only / **main (180 fold tasks)** / extended | pilot first, then main if the gate passes |
| D-E13 | Experiment 11 (G-SCORE) | separate registration later / include now | separate, later |
| D-E14 | Final-test evaluation | not now / pre-register a small final-test comparison after Exp 10 | decide after Exp 10; needs separate approval |

## Operations

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| D-O1 | Disk budget: 18 GiB free | store OOF probabilities only (≈ 17 MB/task, ≈ 3 GB) / also model states | probabilities + meta only; states only for reproduction cells |
| D-O2 | Parallelism | 1 / **2** / 3 workers | 2 (8 GB RAM) |
| D-O3 | Commit policy | commit this review directory? | only on explicit request; nothing committed now |
