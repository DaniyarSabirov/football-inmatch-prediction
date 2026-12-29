# Experiment 11 — phase 2 summary (approved F1–F5, F8, errata; completed 2026-12-29)

**Status.**
- Every approved item is complete.
- **The final test was never loaded.** (Nothing had been committed when this summary was written.)
- F6 and F7 were not executed (see `F6_F7_not_executed.md`).
- Independent re-audit F8: **PASS WITH LIMITATIONS**. All re-derived numbers reproduce; 18 text corrections were
  applied (`F8_reaudit_report.md`).

## Request → deliverable

| # | Request | Result | Where |
|---|---|---|---|
| 1 | Disk check, storage estimate, preserve artefacts | Estimated 3.4 GB, used 4.4 GB (float32 / compressed). No file deleted. One swap-driven disk dip, handled by guards and reduced concurrency (decision log #20) | `decision_log.md` #18–#24 |
| 2 | Errata, CI bug fix, regression tests, recomputation, documentation corrections | `docs/errata_2026-12-28.md` (D1–D31 + E1 + X1–X2). Bug fixed in `src/unified_benchmark/evaluation.py` and `scripts/unified_benchmark/evaluate_all.py`; 7 regression tests. Full re-evaluation: exactly 6 cells changed, historical files untouched. Current standards and 2 docstrings corrected | `errata_recompute/` |
| 3 | Nested decision-layer study (F1) | 14 cells, 280 inner fits. Prior-power R1 raises macro-F1 by +0.063 to +0.093 in every cell (accuracy −0.037 to −0.070). Probabilities unchanged. Per-class trade-offs for all 15 classes | `f1_decision/f1_report.md` |
| 4 | RF temporal / spatio-temporal (F2) | 6 configurations × RF-orig / RF-mix recovered; coverage matrix updated | `phase2/phase2_report.md` (F2), `coverage/` |
| 5 | Markov smoothing (F3) | Interpolated hierarchical Dirichlet: −0.013 to −0.025 nats at H5 for every count chain; the H2 → H5 deterioration is removed | `phase2/phase2_report.md` (F3) |
| 6 | NB de-duplication (F4) | Monotone improvement with de-duplication (4.13 → 2.45 nats raw); evidence weight η = 0.05 gives 1.26; consistent with H7 (not a causal isolation) | `phase2/phase2_report.md` (F4) |
| 7 | Seed robustness (F5) | Decision-rule effects seed-robust (seed range ≤ 0.006 vs effects ≥ 0.08) | `phase2/phase2_report.md` (F5), `f1_decision/f1_seed_robustness.csv` |
| 8 | Calibration beyond the means | Classwise ECE (2 binnings), Murphy REL / RES / UNC, calibration slopes with bootstrap CIs, AUC, conditional-on-current-event and decision calibration, 16 cells. Flexible models close to calibrated per class, with small but significant slope deviations; NB, HNB, RF-mix and raw weighted models miscalibrated | `calibration/`, `phase2/phase2_report.md` (item 8) |
| 9 | Exact CV fold statistics | Outer, 20 inner splits and neural fit / stop partitions: matches, rows, all 15 class counts and shares; all overlaps 0 | `audit_data/fold_statistics_full.{md,csv}` |
| 10 | Four unified tables, no unexplained gaps | Tables A–D rebuilt (no bold; row-wise and column-wise markers), with F2 / F3 / F4 rows. Every cell has an evidence-based status | `tables/revised_tables.md`, `coverage/coverage_matrix.md`, `coverage/missing_results_investigation.md` §4 |
| 11 | F6 / F7 explanation | written; not executed | `F6_F7_not_executed.md` |
| 12 | F8 independent re-audit | separate implementation; all checks pass; text corrections applied | `F8_reaudit_report.md` |

**Tests.** Full suite: 860 passed (`test_and_reproducibility.md` §5). After consolidation: 865 passed.

## Consolidation (2026-12-29)

- **X3 storage defect fixed** (errata X3, decision log #26). Six F4 Gaussian cells were rerun in float64
  (`data/interim/experiment11/f4_nb_f64/`; the originals are kept). Evaluation v2 is in `phase2_v2/` and now gives
  bootstrap CIs for these cells. Examples: V1 gauss vs reference −0.1538 [−0.1572, −0.1505]; V3 −1.4713
  [−1.5018, −1.4443].
- **Correctable F8 limitations resolved.**
  - Joint NB weighting (NB-joint, #27): exploratory; no material gain over NB|H1 after temperature scaling,
    −0.0014 [−0.0035, +0.0008].
  - Inner-fit reproducibility: bitwise (#28).
  - CI callers in Exp 8–10: guarded (#29).
- **Report:** `reports/comprehensive_results_2026_12_29/Comprehensive_Mathematical_Results_v2.0.pdf`, with
  final independent verification in `reports/comprehensive_results_2026_12_29/final_verification_report.md`.

## What phase 2 changes in the overall conclusions

1. **Class imbalance.** The Pass/Carry dominance of the labels is consistent with the argmax rule acting on
   close-to-calibrated, moderately discriminative probabilities (errata X4).
   - Nested prior-power rules reproducibly trade accuracy for minority recall and macro-F1.
   - In the pilot, training-level re-weighting showed no consistent gain beyond this and cost log loss.
   - Recommended for the thesis: unweighted probabilistic benchmark, plus separately reported decision layers (R1
     macro-F1, R3 balanced accuracy).
2. **"More information hurts"** occurs in four model-specific settings:
   - NB / HNB, consistent with double counting (F4);
   - the hard back-off chains at H5, attributable to the estimator and removed by interpolation (F3), and
     SMARKOV → ST-MARKOV at H1 (+0.0012);
   - RF-mix when the clock-only block is added at H1 (H1+T +0.079, H1+S+T +0.0032), and at H5 vs H2 with S;
   - the HMM zone emission.

   It never occurs for MLR, XGB, MLP or LSTM, apart from the seed-level +0.001 at H1+S+T.
3. **The benchmark is complete.** The remaining empty cells (NB / HNB / HMM × T) have documented reasons and low
   expected value.

## Open items (not approved, not executed)

- **F6:** causal possession / direction features for the Pass/Carry/Pressure ambiguity; needs a feature card.
- **F7:** one confirmatory weighted-CE comparison.
- ~~Combined NB weighting~~: done in consolidation (NB-joint, decision log #27).
- **Final test:** frozen choices plus explicit approval.
- ~~Commit / push~~: approved on 2026-12-29, after the pre-commit audit (decision log #36).

The follow-up of 2026-12-29 is in `results/experiment11_followup_2026-12-29/`; the current report is version 2.1.
