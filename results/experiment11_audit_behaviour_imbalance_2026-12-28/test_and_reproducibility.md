# Test and reproducibility report — experiment 11

## 1. Automated tests

| Suite | Tests | Result | What it checks |
|---|---|---|---|
| `tests/test_experiment11_metrics.py` | 7 | pass | strict/clipped NLL (hand example, sklearn), Brier and both decompositions, P/R/F1 with never-predicted classes (sklearn, `labels=0..14`), balanced accuracy, AP with ties (sklearn), ECE edge cases, rank/top-k |
| `tests/test_experiment11_model_math.py` | 7 | pass | MARKOV hard back-off vs hand counts; NB ≡ sklearn CategoricalNB (< 1e-12); torch weighted CE = Σ w_y CE / Σ w_y; sklearn weight scale c ≡ C → cC; weighted saturated model = prior shift and prior correction exact (1e-5); class-weight normalisation; bootstrap macro-F1 ≡ metric module |
| Full repository suite `tests/` (regression check; no existing file was modified) | 849 | pass | everything, including the canonical-task real-data counts |

## 2. Reproduction gates (bitwise)

| Gate | Result |
|---|---|
| Independent raw rebuild vs canonical table and manifest | identical: 690,147 rows; targets, current class, 4 lags, `target_has_360`, period |
| Fold rule re-run (StratifiedGroupKFold, seed 20261027, filtered8 rows) | 5/5 folds identical |
| 410 stored OOF cells: SHA-256 of the probability arrays vs stored | 410/410 identical |
| Strict NLL of all 410 cells recomputed independently vs reported | 410/410 within 1e-6 |
| Pilot MLP H1 / H5 / H5+S+T, fold 0, through the unchanged exp 9 `fold_neural` | bitwise identical to the stored checkpoints (max \|Δ\| = 0) |
| Same three cells through the pilot training copy `train_arm` (weights off) | bitwise identical (max \|Δ\| = 0) |
| Pilot XGB H5+S+T, fold 0, unweighted | bitwise identical to the stored exp 10 checkpoint (174 rounds) |
| Temporal features recomputed from raw timestamps | τ and gaps within 4.5e-13 s; missingness = START exactly |

## 3. How to reproduce

From the repository root, with `.venv`:

```bash
python scripts/experiment11/audit_dataset_rebuild.py          # Audit B part 1 (≈ 40 s)
python scripts/experiment11/audit_folds_and_oof.py            # folds, OOF inventory (≈ 3 min)
python scripts/experiment11/audit_features.py                 # temporal / spatial checks (≈ 1 min)
python scripts/experiment11/behaviour_analysis.py             # all 410 cells (≈ 25 min)
python scripts/experiment11/observation_examples.py
python scripts/experiment11/posthoc_decisions.py              # ≈ 20 min
python scripts/experiment11/information_comparisons.py        # ≈ 5 min
python scripts/experiment11/generalization_gap.py             # xgboost process
python scripts/experiment11/run_stmarkov.py                   # ≈ 8 min
E9_TORCH_THREADS=1 python scripts/experiment11/run_pilot_mlp.py --arm base --configs H1 H5 H5+S+T --folds 0 --gate
zsh scripts/experiment11/run_pilot_lanes.sh                   # MLP pilot, 3 lanes (≈ 1 h 15 min)
python scripts/experiment11/run_pilot_xgb.py --arm base --folds 0 --gate
python scripts/experiment11/run_pilot_xgb.py --arm w0.5 --folds 0 1
python scripts/experiment11/run_pilot_xgb.py --arm w1.0 --folds 0 1
python scripts/experiment11/evaluate_pilot.py
python scripts/experiment11/build_coverage_and_tables.py
python -m pytest tests/test_experiment11_metrics.py tests/test_experiment11_model_math.py
```

**Determinism.**
- **Seeds** are derived from the stored experiments' rules (MLP: exp 9 `derive_seed`; XGB: seed 20261208,
  nthread 6). The pilot seeds are listed in `configs/experiment11_pilot_v1.yaml`.
- **Threads:** torch 1 thread; xgboost 6 threads.
- **Bootstrap:** seed 7, B = 1000.

**Environment.** Python 3.11.1; numpy 2.4.6, pandas 3.0.5, scikit-learn 1.9.0, xgboost 3.1.3 (version asserted by the worker),
torch 2.15.0 (CPU, deterministic algorithms).

**Logs.** All logs are in `logs/` (local, not published).

## 4. Full-suite regression result

`python -m pytest -q tests/` (OMP / VECLIB 1 thread), 2026-12-28: **849 passed, 0 failed, 0 errors** in 1,230 s.
This includes the 14 new experiment-11 tests and the real-data canonical-task tests. Log: `logs/pytest_full_suite.log`.

Automated tests alone do not establish scientific correctness. The conclusions rest on the reproduction gates (§2)
and on the independent re-scoring of every stored cell.

## 5. Phase 2 (2026-12-29)

**Full suite.** After the errata fix and the phase-2 code: **860 passed, 0 failed** (521 s;
`logs/pytest_full_suite_phase2.log`). This is the 849 earlier tests plus 11 new ones:
- `tests/test_experiment11_ci_fix.py` (7): the corrected interval equals the verbatim original and
  `np.percentile` for finite and +∞ replicates, and is corrected for −∞;
- `tests/test_experiment11_markov_smoothing.py` (4): hand calculations, limits and normalisation of the
  interpolated estimators.

**Reproduction gates of phase 2.**
- **F2:** RF\|H5 fold 0 through the F2 wrapper reproduces the stored experiment-9 RF-orig and RF-mix bitwise.
- **Errata:** the full unified re-evaluation reproduces 14/15 output files exactly. The 15th differs in exactly
  the 6 predicted cells.
- **F3:** the hard back-off with (α = 0.1, n_min = 20) is the stored MARKOV estimator. Its tuned variant is
  identical at H1/H2 (|Δ| < 1e-4).

**Re-run order for phase 2.**
1. `scripts/experiment11/run_master_queue.sh`, which runs `f1_inner_oof.py`, `f3_markov_smoothing.py`,
   `f4_nb_dedup.py` and `f2_rf_temporal.py`;
2. `f3_markov_smoothing.py --extend`;
3. `f4_nb_dedup.py --variants V4ext`;
4. `f1_decision_layer.py`, `calibration_deep.py`, `evaluate_phase2.py`, `build_coverage_and_tables.py`;
5. `recompute_unified_after_ci_fix.py` and `fold_statistics_full.py` (independent of the others).

**Storage.** Inner OOF, F2, F3 and F4 are float32 / compressed (decision log #23 for the Gaussian-NB caveat).
Phase-2 artefacts take 4.4 GB in `data/interim/experiment11/` (f1_inner 2.5 GB, f2_rf 0.54 GB, f3_markov 0.58 GB, f4_nb 0.81 GB), plus the 2.4 GB pilot.

## Consolidation (2026-12-29)

**Full suite.** **865 passed, 0 failed** (573 s). This is the 860 phase-2 tests plus 5 storage tests
(`tests/test_experiment11_storage.py`). Those tests check:
- float32 is kept when it is safe;
- float64 is used on underflow, subnormals or excess relative error;
- the result matches what the writers produce.

**Reproduction gates.**
- **Inner OOF (outer fold 0).** MARKOV\|H5, XGB\|H5 and MLP\|H1 retrained through
  `scripts/experiment11/consolidation_inner_repro.sh` are **bitwise** identical to the stored inner OOF.
- **F4 float64 rerun.** The per-fold strict NLL equals the float64 values recorded in the original run's
  metadata (max abs diff 0.0).

**Storage.** `data/interim/experiment11/f4_nb_f64/` adds the float64 F4 V1–V3 cells and NB-joint.
`f4_nb/` is retained unchanged as the historical float32 artefact.

## Follow-up and pre-commit audit (2026-12-29)

**Full suite.** **868 passed, 0 failed**, run in three parallel shards (262 + 363 + 243). This is the 865 tests above plus the 3
tests of `tests/test_experiment11_followup.py`.

**Independent recomputation** (own numpy code; no project metric, bootstrap or decision code):
- F1: decisions R0–R4, re-selected γ, priors, metrics, per-class counts and bootstrap intervals of all 14 cells: 2,952 of 2,952
  comparisons equal to the CSVs (tolerance 1e-9);
- phase 2: 73 cells and their paired intervals: 519 of 519 equal;
- 58 stored benchmark cells: strict NLL, zeros, Brier, accuracy, macro-F1 and balanced accuracy equal. Top-3 depends on the order of
  tied probabilities in count models (errata X10);
- the R4 coordinate ascent (XGB|H5+S+T, fold 0) and the F3 hd estimator (MARKOV H2 all folds, H5 fold 0) reproduce the stored
  offsets and probabilities (max difference 6e-17 and 3e-8, the latter being float32 rounding);
- the 35 report tables, the summary tables and the example file rebuild byte-identically from the CSVs.
