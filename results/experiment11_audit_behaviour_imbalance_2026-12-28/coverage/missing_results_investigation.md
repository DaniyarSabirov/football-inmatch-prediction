# Research Task E — missing model results

Experiment 11, 2026-12-28.

**Sources.**
- Coverage matrix: `coverage_matrix.md` / `.csv`, with a reason per cell.
- Revised tables: `../tables/revised_tables.md`.
- Inventory of every stored OOF artefact: `../audit_data/oof_cell_inventory.csv` (410 cells, all verified).
- Registry rules: `src/unified_spatial_experiment9/registry.py:192-215` (`compatibility`).

## 1. Why cells were empty in the earlier unified tables

| Missing cell(s) in the earlier tables | Status (prompt §13 category) | Evidence | Resolution in experiment 11 |
|---|---|---|---|
| MARKOV × {H_w+S-GEO} | **7 – inappropriate as defined, analogue exists (1 – omitted)** | A count model has no finite state for 40 continuous columns. The registry refuses it ("count model over discrete states; continuous s_t has no exact discrete equivalent"). The **discretised analogue SMARKOV** (S-DISC-ZONE 9 / PRESS 4 / ZP 36 states) **exists for H1/H2/H5** (exp 9) but was printed in a separate column ("H5+S-DISC-ZP") and only for H5 | SMARKOV [S-DISC-ZP] shown for H1/H2/H5 in Table B as a separately labelled row (1.0852 / 1.0139 / 1.0355) |
| MARKOV × {H_w+T} | **1 – omitted** (analogue) | T-MARKOV [T-DISC] exists for H1/H2/H5 (exp 10), but sat in a separate table | in Table C as a labelled row |
| MARKOV × {H_w+S+T} | **4 – implementable, never executed** | SpatialMarkov accepts any discrete state; nobody had registered a product state | **Recovered:** ST-MARKOV [S-DISC-ZP × T-DISC], registered amendment, 5 folds (H1 1.0863, H2 1.0112, H5 1.0357); exploratory |
| HMM × continuous S | **5 – no implementation for this task** (6 – failed historically on another task) | Gaussian emissions failed in experiment 1 (filtered8, Protocol A); only the zone emission is registered | zone-emission rows (H1–H5) shown as an analogue; it degrades the HMM (+0.11 to +0.17 nats) |
| HMM × {+T, +S+T} | **5 – no implementation** | no temporal emission model | not run: exploratory family, worse than MARKOV at every w; low priority |
| NB × S | **analogue** | categorical NB cannot take continuous S; HNB-hist/-gauss(-T) are the registered adaptations | HNB rows in Table B |
| NB / HNB × {+T, +S+T} | **5 – small extension needed** | HybridNB has no feature type for temporal columns; exp 10 registered only MLR/XGB/MLP/LSTM/T-MARKOV | not run. **Low scientific value:** the NB family already deteriorates with correlated features (H7); T adds further correlated columns (zero-gap indicator ↔ gap) |
| RF-orig / RF-mix × {+T, +S+T} | **4 – implementation exists, never executed** | the exp 9 RF fold code takes any column list; exp 10 did not register RF | not run (≈ 10 min/fold for +S+T, ≈ 1.5 h for 6 cells × 5 folds). **Proposed** in the full plan (completes Tables C/D) |
| "HNB-hist-T" etc. read as temporal | **terminology** | "-T" = **temperature scaling** (registry.py:172-176), not temporal features | named explicitly in every table note |
| LSTM × S-only | **7 – inapplicable by definition** | an LSTM needs a sequence; the spatial-only comparator is FusionHead (the head without the LSTM) | FusionHead shown, labelled "not an LSTM" |
| FREQ × any input | **7 – inapplicable by definition** | unconditional by definition | FREQ reported once ("no input": 1.5962) |
| Exp 5/6/7 models (XGB-H5 random search, MLP-H5 8-candidate, LSTM-6C, RF-H5) vs the exp 8/9 fixed-candidate rows | **3 – same population, different protocol** | all on the canonical 690,147 rows; protocol (tuning) differs | kept as separate protocol rows (inventory sources exp5–exp7, unified training/), not merged into the fixed-candidate tables |
| T-MARKOV and other cells shown "--" in the comprehensive table I | **1 – omitted** (table layout) | they existed in table II or in other columns | every existing cell placed in Tables A–D |

## 2. Is Markov fundamentally incompatible with spatial information?

**No.** Spatial information enters a Markov chain through a **discretised state**. It cannot enter through the
continuous S-GEO vector.

| Configuration | ΔNLL | 95 % CI |
|---|---|---|
| SMARKOV [S-DISC-ZP], H1 vs MARKOV\|H1 | −0.073 | [−0.075, −0.072] |
| SMARKOV [S-DISC-ZP], H2 vs MARKOV\|H2 | −0.054 | — |
| SMARKOV [S-DISC-ZP], H5 vs MARKOV\|H5 | −0.031 | — |

For comparison, continuous S-GEO gives XGB −0.114 at H5.

**State-space growth explains the diminishing gain.**

| Level | Possible keys |
|---|---|
| H1 (e_t × q, ZP) | 15 × 36 = 540 |
| H5 (5-event context × ZP) | 15 × 16⁴ × 36 ≈ 3.5·10⁷ |
| H5 (5-event context × ZP × 6 gap levels) | 15 × 16⁴ × 216 ≈ 2.1·10⁸ |

With n_min = 20 and about 5.5·10⁵ training rows, the long contexts are sparse:
- At H5 the full (c_5, q) context is used for 69 % of rows, often with few counts.
- That is why SMARKOV and ST-MARKOV get **worse** from H2 to H5 (+0.022 / +0.025 nats).

**Remedies (proposed, not run).**
- An interpolated hierarchical back-off (the code exists historically in `src/sequence_models/backoff_markov.py`).
- A larger n_min.
- Coarser states.

## 3. Coverage summary (Tables A–D, 17 family rows × 12 configurations)

| Status | Cells |
|---|---|
| verified canonical result (OK) | MLR, XGB, MLP, LSTM: 12/12 each; RF-orig/RF-mix, HNB×4, NB, MARKOV, HMM: H-only and/or S cells as listed |
| recovered in experiment 11 | ST-MARKOV × 3 |
| analogue (separate labelled row) | MARKOV × S/T/S+T, NB × S, HMM × S |
| implementable, never run (S4) | RF-orig/RF-mix × {+T, +S+T} (12 cells) |
| no implementation (S5) | HMM × {+T, +S+T}; NB/HNB × {+T, +S+T} |
| inapplicable by definition (S7) | FREQ × inputs; LSTM × S-only |

No missing cell remains unexplained. The only scientifically meaningful gap still open is RF × {+T, +S+T}. It is
cheap and proposed for the full plan. HNB+T and HMM+T are documented as low-value extensions; they are not
forced.

## 4. Update after phase 2 (approved F2 / F3 / F4; 2026-12-29)

| Previously open | Resolution |
|---|---|
| RF-orig / RF-mix × {H1, H2, H5} × {+T, +S+T} (status S4) | **Recovered (F2)**, experiment-9 protocol unchanged; reproduction gate bitwise. RF-mix: H1+T 1.2372, H2+T 1.0672, H5+T 1.0491, H1+S+T 1.0161, H2+S+T 0.9588, H5+S+T 0.9683. RF-orig is +∞ (exact zeros) except at H2+T. Details: `../phase2/phase2_report.md` |
| Markov sparsity remedy (proposed) | **Recovered (F3)**: interpolated hierarchical-Dirichlet rows MARKOV-HD, SMARKOV-HD, T-MARKOV-HD and ST-MARKOV-HD for every applicable window (labelled estimator rows, not replacements of the stored cells) |
| NB / HNB de-duplication (proposed) | **Recovered (F4)** at H5+S only (registered scope): V1–V3 column sets, V4 evidence weight |
| HNB / NB × T, HMM × T | still **not implemented (S5)**. Justification unchanged; F4 shows that the NB family's failures come from double-counted correlated evidence, and the T block adds further correlated columns (zero-gap indicators ↔ gaps), so the expected value is low |

After phase 2, every cell of Tables A–D is a verified result, a result recovered in experiment 11, a labelled
analogue / estimator row, or a cell with a documented reason (S5 / S7). No cell is unexplained
(`coverage_matrix.md`).
