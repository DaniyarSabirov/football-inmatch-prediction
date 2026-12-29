# Independent Audit B — canonical dataset and cross-validation

Experiment 11, 2026-12-28. Task `actions15_360current_v1` (unchanged). Final-test matches: never opened.
Every number below was recomputed by experiment-11 scripts; none is copied from earlier reports.

| Script | Output |
|---|---|
| `scripts/experiment11/audit_dataset_rebuild.py` | `rebuild_checks.json` |
| `scripts/experiment11/audit_folds_and_oof.py` | `fold_statistics.csv`, `fold_class_counts.csv`, `fold_reproduction.json`, `oof_cell_inventory.csv`, `audit_folds_summary.json` |
| `scripts/experiment11/audit_features.py` | `feature_audit.json`, `sgeo_missingness.csv` |

## 1. Verdict

| Claim | Result | Classification |
|---|---|---|
| 304 development (Tier B) matches | 304 = 334 development − 30 pilot; equal to the manifest's match set | correct and verified |
| 690,147 canonical evaluation rows | 690,147, **re-derived from the raw StatsBomb files by an independent implementation** of protocol §1–4 | correct and verified |
| 15 target classes | 15, canonical order; class counts below | correct and verified |
| 5 match-grouped folds | 5 folds, pairwise disjoint validation sets that partition the 304 matches; 0 train/validation match overlap in every fold | correct and verified |
| fold assignment reproducible | `StratifiedGroupKFold(5, shuffle=True, random_state=20261027)` on the experiment-2 **filtered8** evaluation rows reproduces 5/5 folds exactly | correct and verified (documentation note: `folds.json` is stored under `scenarioD15/` but was built from the filtered8 rows) |
| final-test isolation | 0 of the 83 final-test ids in the development set, the manifest, any fold, or any opened file | correct and verified |
| OOF coverage | all **410** saved OOF cells cover every row exactly once, with per-fold rows equal to the manifest folds, valid probabilities and SHA-256 matching the stored value | correct and verified |
| reported strict log losses | every one of the 410 cells reproduces a reported strict NLL to within 1e-6 | correct and verified |

**No discrepancy that changes any number was found.**

## 2. Independent re-derivation from raw data

`audit_dataset_rebuild.py` does not import the project's task builder. It re-implements, from the protocol text:
- the 15 types, read in StatsBomb `index` order;
- companion rules K1–K3, using the immediately preceding raw record, the same timestamp and a `related_events` link in either direction;
- the exclusion of period 5;
- targets within (match, period) only;
- the usable-360 rule (`event_uuid` = event id and a non-empty freeze frame).

| Quantity | Rebuild | Project table |
|---|---|---|
| observations | 782,377 | 782,377 |
| transitions | 781,735 | — |
| eligible rows | 690,147 | 690,147 (table) / 690,147 (manifest) |
| eligible rows whose target lacks 360 | 52,956 | 52,956 (protocol) |
| companions removed (Tier B) | K1 5,832, K2 11,135, K3 607 | — (the protocol reports development-wide counts) |

Every one of the following row-wise checks is identical between the rebuild and the manifest:
- the event ids of all observations;
- the event ids of all rows;
- the target class;
- the target event;
- the current class;
- **all four history lags** e_{t−1}…e_{t−4}, with START = 15 before the sequence start;
- `target_has_360` and the period.

Period-5 rows: 0. Targets crossing a match or period: 0.

## 3. Fold statistics (exact)

| Fold | Train matches | Validation matches | Train rows | Validation rows | Validation share |
|---|---|---|---|---|---|
| 0 | 244 | 60 | 552,724 | 137,423 | 19.91 % |
| 1 | 243 | 61 | 552,322 | 137,825 | 19.97 % |
| 2 | 243 | 61 | 551,095 | 139,052 | 20.15 % |
| 3 | 243 | 61 | 552,457 | 137,690 | 19.95 % |
| 4 | 243 | 61 | 551,990 | 138,157 | 20.02 % |
| total | — | 304 | — | 690,147 | 100 % |

Class counts of the validation folds (training counts are total − validation; full table in `fold_class_counts.csv`):

| Class (id) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Total | Share |
|---|---|---|---|---|---|---|---|
| Pass (0) | 55,064 | 55,910 | 55,590 | 55,234 | 55,542 | 277,340 | 40.19 % |
| Carry (1) | 45,075 | 45,740 | 45,760 | 45,503 | 45,650 | 227,728 | 33.00 % |
| Ball Recovery (2) | 5,388 | 5,301 | 5,307 | 5,275 | 5,289 | 26,560 | 3.85 % |
| Clearance (3) | 2,105 | 1,997 | 2,080 | 2,094 | 2,018 | 10,294 | 1.49 % |
| Dribble (4) | 1,594 | 1,660 | 1,689 | 1,648 | 1,625 | 8,216 | 1.19 % |
| Shot (5) | 1,458 | 1,419 | 1,414 | 1,472 | 1,449 | 7,212 | 1.05 % |
| Miscontrol (6) | 1,411 | 1,482 | 1,401 | 1,468 | 1,485 | 7,247 | 1.05 % |
| Dispossessed (7) | 1,240 | 1,228 | 1,300 | 1,244 | 1,268 | 6,280 | 0.91 % |
| Pressure (8) | 17,398 | 16,165 | 17,828 | 16,996 | 17,122 | 85,509 | 12.39 % |
| Duel (9) | 1,421 | 1,404 | 1,336 | 1,323 | 1,367 | 6,851 | 0.99 % |
| Interception (10) | 1,078 | 1,377 | 1,191 | 1,310 | 1,254 | 6,210 | 0.90 % |
| Block (11) | 2,100 | 2,111 | 2,148 | 2,066 | 2,160 | 10,585 | 1.53 % |
| Goal Keeper (12) | 651 | 617 | 612 | 647 | 622 | 3,149 | 0.46 % |
| Foul Committed (13) | 1,316 | 1,318 | 1,268 | 1,295 | 1,210 | 6,407 | 0.93 % |
| 50/50 (14) | 124 | 96 | 128 | 115 | 96 | 559 | 0.08 % |

The largest absolute deviation of any fold's class share from the pooled share is 0.66 percentage points
(Pressure, fold 1). The smallest training count of any class in any fold is 431 (50/50, fold 2), so no class is
ever absent from training.

## 4. Methodological checks

| Item | Evidence | Status |
|---|---|---|
| History windows | rebuild identical for all lags (§2); START = 15 only before the sequence start; e_t never START | verified |
| Current/next alignment, boundaries | rebuild identical; 0 cross-boundary targets | verified |
| Missing 360 snapshots | rows require a current usable snapshot; the target does not (52,956 rows) | verified, as specified |
| Temporal features (Exp 10) | τ and Δτ_{t,i} = τ_{t−i+1} − τ_{t−i} (i = 1–4) recomputed from raw timestamps: max abs diff 4.5e-13 s; a gap is missing **exactly** where the window holds START; no negative gaps; zero gaps (Δτ = 0) in 5.8–6.0 % of rows; the zero indicator is consistent. No τ_{t+1}, `duration` or possession id is used | verified (no future leakage) |
| Spatial features (Exp 8) | 31/40 S-GEO columns have missing values; 10.1 % of rows have ≥ 1 missing S-GEO value; exact duplicates `actor_distance_to_goal_line = 105 − actor_x` and `actor_distance_to_touchline = 34 − centreline distance` (max dev 3e-15); 4 further pairs with \|r\| > 0.95 | verified; the duplicates matter for NB (Audit A, H7) |
| Fold-specific preprocessing | MLR/MLP/LSTM preprocessor fitted on outer-training rows only (code reconstruction, `audit_math/reconstruction_discriminative_models.md` §1.1, §4.1); in exp 9/10 neural models it includes the early-stopping matches (no labels, no validation rows) | verified; documentation inconsistency (exp 9 config text) |
| Hyperparameter selection | unified benchmark: nested leave-one-inner-fold-out (MARKOV α, NB α, MLR C, MLP/LSTM/RF candidates). **Exp 8–10: one a-priori candidate (XGB θ_A, MLR C = 10, MLP/LSTM candidate F)**; only XGB rounds and the neural early-stopping epoch are data-selected; the tuning-sensitivity arms cover H5 and H5+S-GEO | verified; the reports should state "fixed a-priori candidate" for Exp 8–10, not "nested hyperparameter selection" |
| Early stopping | neural: 10 % of the fit's own training matches; XGB: pooled inner-held folds; no outer-validation match is used | verified |
| Training–validation contamination | leakage asserts in every worker; OOF row sets exactly equal to the folds (410/410 cells); the pilot reproduction gate re-trained 3 MLP cells bitwise | verified |
| Comparability of populations | all 410 cells evaluate the identical 690,147 rows | verified |
| HMM training population | EM uses all canonical events of the training matches, **including events without a 360 snapshot** (626,421 vs 552,724 eligible rows, fold 0) | protocol deviation in an exploratory family (undocumented in the Exp 9 protocol); evaluation rows unaffected; the HMM remains worse than MARKOV, so no conclusion depends on it |

## 5. Defects found in experiment 11's own audit scripts (corrected and documented)

1. The first OOF verification hashed the `.npy` file, while the writers hash `np.ascontiguousarray(p).tobytes()`.
   As a result, 367 cells falsely failed. The script was corrected to use the writers' convention; all 410 cells now pass.
2. The first fold-reproduction attempt used the scenarioD15 rows and reproduced 0/5 folds. The code that built the
   folds (`run_markov_hmm_cost_sensitive_v2.py:130-133`) uses the filtered8 rows; with those rows the reproduction is 5/5.
