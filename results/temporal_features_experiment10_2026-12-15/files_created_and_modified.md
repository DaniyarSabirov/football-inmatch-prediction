# Experiment 10A/10B: files created and modified

**Repository-tracked files.** None was modified; `git diff` is empty.
**Historical experiments.** No result, dataset or configuration of Experiments 1–9 or of the unified audit was changed.
**Final test.** No final-test file was read.
**Git.** Nothing was committed or pushed.

## Modified (local, git-ignored)

| File | Change |
|---|---|
| `CLAUDE.local.md` | New section "Notation and terminology" (D-N4); version line updated |

## Created: documentation

| File | Purpose |
|---|---|
| `docs/mathematical_notation_standard.md` | Notation standard (D-N1) |
| `docs/model_and_feature_terminology.md` | Terminology registry, temporal groups, annotation caveat (D-N2) |
| `docs/notation_migration_map.md` | Migration map (D-N2/D-N3) |
| `docs/errata_2026-12-15.md` | Errata A–F (D-N3) |
| `reports/progress_2026_12_15/Bachelor_Thesis_Progress_Report_2026-12-15_v1.1.{tex,pdf}` | Corrected progress report; v1.0 unchanged |

## Created: Experiment 10 code and configuration

| File | Purpose |
|---|---|
| `configs/temporal_features_experiment10_v1.yaml` | Frozen registration (sha256 `925d1f60…`) |
| `src/temporal_experiment10/{__init__,features,data,progress}.py` | Temporal features `temporal_v1`, loaders, progress file |
| `scripts/temporal_experiment10/build_features.py` | Builds the feature table, manifest and feature cards |
| `scripts/temporal_experiment10/verify_inputs.py` | Gate 1 |
| `scripts/temporal_experiment10/run_worker.py` | Fold-task worker (smoke / reproduction / primary) |
| `scripts/temporal_experiment10/check_reproduction.py` | Gate 3 |
| `scripts/temporal_experiment10/evaluate_pilot.py` | Pilot evaluation |
| `scripts/temporal_experiment10/make_pilot_figures.py` | Report figures |
| `scripts/temporal_experiment10/summarise_resources.py` | Runtime, memory and disk |
| `tests/test_temporal_experiment10.py` | 18 pre-training tests |

## Created: data artefacts (`data/interim/temporal_experiment10/`, about 440 MB)

| Path | Content |
|---|---|
| `temporal_features.parquet`, `temporal_features_manifest.json` | 690,147 rows; content sha256 `992d565f…` |
| `checkpoints/smoke/` | 8 smoke fits (gate 2; not results) |
| `checkpoints/reproduction/` | 4 fold-0 baseline re-runs (gate 3) |
| `checkpoints/primary/{XGB/H5_T, XGB/H5_S_T, MLR/H5_T}/fold0-4` | Pilot out-of-fold predictions (`proba.npy`, `row_id.npy`, `meta.json`; no model states) |

## Created: results (`results/temporal_features_experiment10_2026-12-15/`)

| Path | Content |
|---|---|
| `concern_resolutions.md`, `decision_log_completed.md`, `files_created_and_modified.md` | Documentation |
| `registration/temporal_features_experiment10_v1.frozen.yaml` | Copy of the frozen registration (same sha256) |
| `feature_cards/temporal_feature_cards.csv` | Feature cards |
| `tests/` | `exp10_tests.txt` (18 passed); `full_regression_suite.txt` (834 passed); `gate1_*`; `gate2_smoke.txt`; `gate3_reproduction.{json,csv}` |
| `pilot/` | Paired comparisons, equivalence sensitivity, per-model / per-class / per-fold / per-match / subgroup tables, `pilot_summary.json` |
| `resources/` | Fold-task runtimes, memory, disk |
| `report/` | Pilot report (LaTeX source, PDF, figures) |
| `logs/`, `progress.json` | Worker logs and progress |

## Stage 10C and final analysis (16 December 2026)

Created or modified after the approval of 10C. No tracked file was modified (`git diff` is empty), and no
earlier result was overwritten.

### Code (new or extended, untracked)

| File | Purpose |
|---|---|
| `scripts/temporal_experiment10/run_worker.py` | **Extended:** T-MARKOV family (`tmarkov_state`, `run_tmarkov`). The XGB, MLR and neural paths are unchanged. |
| `scripts/temporal_experiment10/run_10c_queue.sh` | Two-queue 10C runner with the swap guard |
| `scripts/temporal_experiment10/watch_10c.sh` | Heartbeat monitor |
| `scripts/temporal_experiment10/evaluate_10c.py` | Full evaluation: 8 confirmatory comparisons with Holm, plus all descriptive comparisons |
| `scripts/temporal_experiment10/make_final_figures.py` | Final report figures |
| `scripts/temporal_experiment10/unified_comparison.py` | Comparison with Experiments 8 and 9 |
| `scripts/temporal_experiment10/audit_exp10.py` | Audit: 21 checks |
| `tests/test_temporal_experiment10.py` | **Extended:** test 19, covering the T-MARKOV state bins (19 tests pass) |

### Data artefacts

`data/interim/temporal_experiment10/checkpoints/primary/` holds 180 new fold tasks; in total 195 of 195 are
complete. `checkpoints/audit_rerun/` holds the two determinism re-runs.

### Results

| Path | Content |
|---|---|
| `final/` | Model metrics; per-class metrics; calibration bins; training summary; confirmatory comparisons (with Holm); equivalence sensitivity; descriptive comparisons; all comparisons × all metrics; neural seed variability; per-class, per-match and subgroup deltas; calibration investigation; unified comparison and increments; `summary.json` |
| `audit/` | `audit_checks.csv`, `audit_summary.json`, `mlr_convergence.csv` |
| `report_final/` | `Experiment10_Final_Report.{tex,pdf}`, `figures/` (12 PNGs) |
| `logs/10c/`, `logs/evaluate_10c.out`, `logs/audit_exp10.out` | Logs |
| `resources/` | Refreshed to cover all 195 fold tasks. The legacy key prefix `pilot_` in `resources_summary.json` covers pilot and 10C together. |
