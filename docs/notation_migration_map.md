# Notation migration map

**Status.** Adopted 2026-12-15 (decisions D-N1–D-N3). Historical documents are not rewritten; the corrections in §1 are recorded in `docs/errata_2026-12-15.md` and, for the progress report, in the new version `reports/progress_2026_12_15/*_v1.1.*` (the original is preserved).

**Policy.**
- **Historical documents** (Experiments 1–9 results, docs/thesis 00–10, the 15 Dec progress report) are not rewritten in place. Errata are recorded in one new file, `docs/errata_2026-12-15.md`.
- **The progress report** is a deliverable, so it may get a corrected *new version*. The original PDF is kept.
- **New documents** follow the standard from the start.

## 1. Corrections of errors (Issues A–F)

| Existing text | Corrected text | File (line) | Type | Action |
|---|---|---|---|---|
| "The order-$(w-1)$ chain conditions on the full window" | "The back-off chain of maximum order $w$ conditions on the full window" | reports/progress_2026_12_15/…tex (l.462) | Error A | new report version v1.1 |
| "whose order-4 contexts are too sparse" | "whose order-5 contexts are too sparse" | same (l.817) | Error A | v1.1 |
| "unified (new, order 4)" | "unified (new, max order 5)" | results/unified_benchmark_audit_2026-12-07/feature_definitions.md (l.94) | Error A (historical) | erratum only |
| "The order-4 chain uses a simple…" | "The order-5 (H5) chain …" | …/limitations.md (l.34) | Error A (historical) | erratum only |
| "sparse order-4 contexts" | "sparse order-5 contexts" | …/executive_summary.md (l.48) | Error A (historical) | erratum only |
| provenance "unified refit, order-4 back-off" | unchanged (CSV data value) | …/model_comparison.csv | Error A (historical data) | erratum only; never edit results CSVs |
| "Because the output passes through a softmax, no probability is exactly 0." | see claim_verification_matrix.csv, row B | report (l.585–586) | Error B | v1.1 |
| "average per-event likelihood ratio $e^{\Delta L}$" | "geometric-mean per-event likelihood ratio …" | report (l.725–726) | Error C | v1.1 |
| "because correlated spatial columns violate conditional independence" | "consistent with, but not proven to be caused by, …" | report (l.99–101, l.971–972) | Error D | v1.1 |
| "show the failure of the conditional-independence assumption" | same correction | results/unified_spatial_benchmark_experiment9_2026-12-09/limitations.md (l.43) | Error D (historical) | erratum only |
| "(…, score state)" listed as temporal | separate "match context" | report (l.106, l.395, l.1202) | Error E | v1.1 |
| "accuracy advantage … ≤0.005 nats" | "log-loss advantage …" | report (l.1022) | Error F | v1.1 |
| "'temporal' information in this report means the ordered event history" | "sequential information (H_w); temporal = physical time" | report (l.107) | Terminology | v1.1 |

## 2. Symbol migration (new documents only)

| Existing | Standard | Where used now | Rationale |
|---|---|---|---|
| `w_c`, `W` (MLR weights) | `β_c`, `B_β` | report §4.5; docs/thesis/02 | `w` is the window length |
| `h_i` (XGB hessian) | `g^{(2)}_{i,c}` | report §4.8 | `h_t` is the LSTM state |
| `m` (min count 20) | `n_min` | report §4.3; models_count.py docstring | `m` reads as order or round |
| `C_{a,c}`, `N_a` (counts) | `n(a,c)`, `n(a)` | docs/thesis/02, report §4.2 | `C` is the MLR hyperparameter |
| `S`, `s_t` (HMM state) | `q_t` | report §4.4 | `S` is spatial |
| `α_t(i)` (forward) | `f_t(j)` | report §4.4 | `α` is the Lidstone pseudo-count |
| `π` (HMM initial) | `ρ` | report §4.4 | `π` is the class prior |
| `λ` (RF-mix weight) | `ω` | report §4.7 | `λ` is the L2 penalty |
| `T` (trees / temperature / sequence length) | `n_tree` / `κ` / `n_s` | report §4.6–4.7, §4.10 | `T` is the temporal block |
| `M` (boosting rounds) | `n_round` | report §4.8 | — |
| fold `f` | `v` | report §5 | `f_r` is a tree |
| ChatGPT `h`, `m`, `k`, `C_t`, `w_k`, newest-first `H_t^{(h)}` | `w`, (order = w), `c`, `𝐠_t`, `β_c`, oldest-first `H_t^{(w)}` | ChatGPT proposal only | collisions (notation_audit.md §2) |
| `V` = 15 (Exp 7 docs) vs `V = 16` (models_neural.py) | `K = 15` classes; `K+1 = 16` symbols including `<START>` | docs/thesis/10; models_neural.py l.39 | one symbol, one value |

## 3. Files that need a full read before any migration

These were not read line by line in this review:
- `docs/thesis/00–10`
- `docs/sequence_models_code_guide.md`
- `results/*/report/**/*.tex` (Exp 8, Exp 9, unified audit)
- the Exp 9 `study_guide/`
