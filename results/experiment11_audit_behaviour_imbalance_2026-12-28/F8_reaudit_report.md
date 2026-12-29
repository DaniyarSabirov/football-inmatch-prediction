# Experiment 11 — F8 independent re-audit

Date: 2026-12-29. Task: `actions15_360current_v1`, 690,147 evaluation rows, 304 matches, 5 match-grouped outer folds.
Scope: the new experiment-11 artefacts (F1 inner OOF, F2 RF, F3 Markov smoothing, F4 NB), the phase-2 / F1 /
calibration results, the revised Tables A–D and errata E1.

**Independence.** All metrics were recomputed with the auditor's own code (numpy / pandas, plus sklearn for AUC and one
logistic-regression cross-check). No module from `src/experiment11/`, `scripts/experiment11/`,
`src/unified_benchmark/evaluation.py` or `src/spatial_experiment8/evaluation.py` was imported to compute a metric.
There is one exception, for check G only: the corrected `percentile_interval` was imported so that the function under
test could be run on toy inputs.
The scripts are in a temporary directory outside the repository (`common.py`, `check_AB.py`, `check_C.py`,
`check_DE.py`, `check_F.py`, `check_G.py`, `check_H.py`, `check_tables.py`, `check_claims.py`, `check_md.py`). They
are temporary and are not part of the repository.

**Safety.**
- The manifest loader asserts that none of the 304 manifest matches is among the 83 `final_test_match_ids`. The
  assertion passed, and no other match data was opened.
- No existing file was modified. No model was trained; H is a closed-form count estimate.
- One heavy process was run at a time, and no prediction files were written.

## Summary of checks

| Check | Result | Key numbers |
|---|---|---|
| A. Coverage and validity (F1 inner, F2, F3, F4) | **PASS** | 460 fold blocks (F1 70, F2 60, F3 240, F4 90). Every block matches the manifest rows exactly, with no duplicates; all values are finite and ≥ 0; max \|row sum − 1\| = 5.4e-8. F1 `inner_fold.npy` = manifest fold for every row |
| B. Isolation of the F1 inner fits; final test | **PASS** | 70/70 (cell, outer fold): the 4 inner folds = {0..4}∖{v}. For each, `inner_train_class_counts`, `inner_train_rows` and `inner_held_rows` equal the manifest counts of folds ∉ {v, u}. 0 final-test matches in the manifest |
| C. F1 recomputation | **PASS** | 6 cells (the 4 required, plus MARKOV\|H5 and XGB\|H5) × 5 folds: γ\* and γ\*\* re-selected = stored, 30/30. Inner macro-F1 / balanced accuracy / R4 inner F1: max \|Δ\| = 8e-17. Outer R0–R4 macro-F1, balanced accuracy, accuracy, per-class recall and precision: max \|Δ\| = 1.1e-16; predicted counts are identical |
| D. Phase-2 metrics, all 96 cells | **PASS** | Strict NLL max \|Δ\| = 4.4e-16. True-class zero counts 96/96 and exact-zero entry counts 96/96 identical. Macro-F1 max \|Δ\| = 1.1e-16, accuracy 5.6e-17, balanced accuracy 8.3e-17. Gaussian F4: pooled Σ n_k·nll_k / N from the float64 metadata = reported value (\|Δ\| ≤ 2.2e-16) |
| E. Comparisons, 7 rows spot-checked | **PASS** | Δ strict NLL and Δ macro-F1 point estimates equal the stored values to ≤ 1e-15. Each lies inside its reported CI, with the same sign. For the infinite-NLL row (RF-orig\|H1) the "zero rows 17 / 86" note is correct |
| F. Calibration, XGB\|H5+S+T, all 15 classes | **PASS** | Equal-mass ECE (rank-floor binning) max \|Δ\| = 2.5e-15; with `array_split` binning \|Δ\| ≤ 2.7e-6. Equal-width ECE identical. Recalibration slope / intercept by own IRLS: \|Δ\| ≤ 3.3e-16 / 1.8e-15. sklearn (C = 1e12) agrees to 3e-9 (6 classes). Own AUC = stored (3e-16) |
| G. Errata E1 | **PASS** | Toy example: B = 1000 with 30 replicates −∞. Old version → (+inf, 0.948); new → (−inf, 0.948). Finite replicates: new = `np.percentile`, max \|Δ\| = 2.2e-15. `diff_report.csv`: exactly 6 changed cells; an independent cell-by-cell diff of all 15 recomputed files finds the same 6. The historical `statistical_comparison.csv` is tracked; `git diff` is empty, and row 492 `ci95_low` is still `inf` |
| H. Own hierarchical-Dirichlet chain, MARKOV H5 hd, fold 0 | **PASS** | β = 200 (from `fold0.json`). Max \|own − stored\| = 3.0e-8 (float32). Own outer NLL 1.055536801130102 = meta float64 value exactly. Unseen-context rows by level: 0 / 6 / 68 / 407 / 1678 |
| Revised Tables A–D (extra) | **PASS** | 131 available cells recomputed from the artefacts (strict NLL, zeros, macro-F1, balanced accuracy, accuracy): max \|Δ\| = 2.2e-16. 524 Markdown values agree with the recomputation to 4 decimals, with 0 mismatches. Macro-AP was not recomputed |
| I. Claims | **PARTIAL** | About 150 numeric claims were verified. 11 numeric or wording discrepancies were found (none changes a headline number), and 6 statements overstate the evidence (below) |

## Details

### A / B
- **F1 inner OOF.** Each `outer<v>` block holds exactly the rows with fold ≠ v. Each inner held fold u holds the rows
  with fold = u. `complete = true` in all 70 metas.
- **What check B shows.** The class-count and row-count equalities show that every inner model's recorded training
  set is the 3-fold set {v, u}ᶜ. This is necessary for isolation. It does not by itself prove that the trainer used
  no other data: the per-row training indices are not stored.
- **F4 Gaussian variants.**
  - Row sums are valid in float32; the underflow affects only small entries.
  - The float32 files contain true-class zeros: 431 / 400 / 290 rows for V1–V3 raw, and 1 / 1 / 8 for V1–V3 −T.
    The reported strict NLL (and `n_true_class_zero = 0`) therefore rests entirely on the float64 values in `meta`.
  - The pooling arithmetic was verified. The float64 values themselves cannot be checked from the stored artefacts.

### C — F1
- **Tie rule.** For each grid value γ the rule was re-implemented as argmax of log p − γ log π (smallest γ on ties).
- **Priors.**
  - Inner: π from the meta `inner_train_class_counts`, row by row according to `inner_fold`.
  - Outer: π = the class frequencies of the manifest rows with fold ≠ v.
- **R4.** The stored offsets reproduce the stored inner macro-F1 values (Δ ≤ 8e-17). The coordinate-ascent search
  itself was not re-run.

### D / E
- **Comparisons spot-checked:**
  - F2 T at H1 (RF-mix);
  - F2 T given S at H5;
  - F3 hd vs stored at H5 (MARKOV);
  - F3 H1→H5 under ad (ST-MARKOV);
  - F4 V3 (hist-T);
  - F4 spatial at η (NB\|H5 → HNB-hist V4ext);
  - F2 RF-orig\|H1 (infinite strict NLL).
- **Bootstrap.** The CIs were not reproduced (as specified).

### G — E1
- **Old code.** It tested `np.isfinite(r[hi])` and returned +inf, so a −∞ lower neighbour produced +inf. The old
  `ci_excludes_zero` also required a finite lower bound. As a result, (inf, −0.0188) was flagged False.
- **Corrected output.** It gives (−inf, −0.0188), with excludes-zero = True.
- **The 6 changed cells.** Rows 444/456/468/480/492 `ci95_low` (inf → −inf), and row 492 `ci_excludes_zero`
  (False → True). Row indices are 0-based data rows.
- **Not verified.** The statement that Exp 8–10 call the function only on finite replicates.

## Discrepancies (numeric / wording)

| # | Location | Reported | Verified value |
|---|---|---|---|
| 1 | phase2 F4: "Spatial information *helps* NB once its weight is reduced 20-fold" | stated generally | True only for the raw variant (−0.0202, every match improves). The temperature-scaled counterpart, `F4 spatial evidence at weight eta-T` (NB-T\|H5 1.1990 → HNB-hist-T V4ext 1.2192), is **+0.0202 (worse)**, with only 5.3 % of matches improving. This row is in `phase2_comparisons.csv` but is not mentioned in the report |
| 2 | phase2 F3: "every extended selection was interior" | interior | T-MARKOV `hard_ext` H1 selects n_min = 2000, the upper edge of the extended grid, in all 5 folds (`at_grid_edge = true`). The reported T-MARKOV\|H1 (F3 hard) cell uses the unextended grid, with 4/5 folds at the edge: 1.158038 vs mean fold value 1.157973 for hard_ext. The effect is negligible, but the statement is false |
| 3 | phase2 F3 concl. 2: "Tuning n_min alone recovers about half of the gain" | ≈ 50 % | 51–77 %: MARKOV 76 %, SMARKOV 56 %, T-MARKOV 77 %, ST-MARKOV 51 %. Also, both α and n_min were tuned |
| 4 | phase2 F3 concl. 2: hd leaves H1/H2 unchanged, \|Δ\| ≤ 0.001 | ≤ 0.001 | ST-MARKOV H2: −0.00108 |
| 5 | f1_report §2: γ\* "0.65–0.80 at H1" | 0.65–0.80 | 0.60–0.80 (MLP\|H1 selects 0.60) |
| 6 | f1_report §1: "Every CI excludes 0. The same pattern holds in every cell." | same pattern | The CIs do exclude 0, but the R3 Δ macro-F1 **changes sign**. It is negative in every H1 cell (MARKOV −0.031, MLR −0.031, XGB −0.030, MLP −0.006) and positive in every other cell (+0.010 to +0.060) |
| 7 | f1_report §3: "50/50 and Interception stay poor under every rule (R1 recall 0.045 / 0.051)" | poor under every rule | Under R2 / R3, recall is 0.633 / 0.549 (50/50) and 0.525 / 0.479 (Interception). What stays poor is precision (≤ 0.039) and F1 |
| 8 | phase2 F4 concl. 3: "far from MLR (1.024) and XGB (0.931) at comparable information" | 1.024 / 0.931 | These are the H5+S+T values. The comparable H5+S values are MLR 1.0270 and XGB 0.9387 (the conclusion is unchanged) |
| 9 | phase2 F5: "Seed variation (≤ 0.006)" | ≤ 0.006 | R1 balanced-accuracy seed range = 0.0064 (macro-F1 range ≤ 0.0026) |
| 10 | phase2 F2 table: column "RF-orig strict NLL (exact zeros)" | e.g. H2+T "(0)" | The count is of rows with a zero true-class probability, not of exact-zero entries: RF-orig\|H2+T has 0 such rows but 4,531 exact-zero entries. The Macro-F1 / balanced-accuracy columns are the RF-mix values, but they are not labelled as such |
| 11 | phase2 item 8: slope CIs that exclude 1 | Carry, 50/50, Shot, Clearance, Dribble, Ball Recovery, Block | Correct as listed, but incomplete: Dispossessed [1.001, 1.038] also excludes 1 |

**Verified exactly** (selection). F1:
- the F1 §1 table (all 25 numbers) and the Pass + Carry shares;
- the paired Δ of R1 / R3 / R4;
- R1 Δ macro-F1 +0.063 (MLP\|H1) to +0.093 (XGB\|H5), with accuracy costs 0.037–0.070;
- optimism: R1 mean 0.0012 (sd 0.0042, max 0.013), R4 0.0040 (max 0.040);
- the Stage 6 values 0.3187 / 0.3099;
- the seed values and the frequency-group table;
- the per-class R1 vs argmax values.

Phase 2:
- the F2 NLL table and matched effects;
- RF-mix H2→H5 with S (+0.0135) and with S+T (+0.0094), with 304/304 matches worse;
- all F3 NLL table entries and the H2→H5 table;
- the selected-parameter statements (except #2);
- the F4 table (NLL, Δ, columns 38 / 35 / 26, shares of confident errors 23.7 / 22.5 / 20.4 / 15.4 / 10.0 %,
  recomputed);
- η_H = 0.6 and η = 0.05 (interior after the extension);
- the MLP seed NLL ranges 0.0006 / 0.0011;
- the item-8 table entries checked (mean ECE, slope ranges, AUC, Σ REL);
- for XGB\|H5+S+T: AUC Pressure 0.779 / Shot 0.965; Σ RES 0.18 → 0.26; decision calibration GK 0.448 vs 0.321 and
  Duel 0.426 vs 0.379; conditional gap 50/50 0.039 (546 rows); frequent current classes ≤ 0.0012.

## Statements that overstate the evidence

1. **phase2 F3 concl. 1.** "a smoothing artefact, **not a property of the data** … supports … **causally**".
   - The estimator swap (same rows, features and folds) does isolate the estimator. "Attributable to the hard
     back-off estimator" is supported.
   - "Not a property of the data" goes further. Under hd, ST-MARKOV H2→H5 is +0.0003 (CI includes 0): the
     deterioration is removed, not reversed. The stored MARKOV never deteriorated (−0.0009).
   - The same report labels F3 exploratory, which conflicts with "causally".
2. **phase2 F3 concl. 5.** "This is a decision-rule effect (see F1)". F1 was not applied to the F3 cells, so this
   should read "consistent with".
3. **phase2 F4 concl. 1.** "causal evidence for H7: … driven by double-counted, correlated evidence, not by
   uninformative spatial features".
   - The V1→V3 dose-response confounds the number of removed columns with which columns were removed.
   - A block weight η corrects over-confidence from any misspecification, not specifically from double counting.
   - With temperature scaling, spatial evidence at η does not help (#1).
   - F4 is labelled exploratory in the same report.
   - Suggested wording: "consistent with H7".
4. **f1_report §3.** "Their information content, not the decision rule, limits them (Hypothesis 4)". No experiment
   isolates this cause, and 50/50 has a one-vs-rest AUC of 0.953. Suggested wording: "consistent with limited
   separability at very low base rates".
5. **f1_report §4 header, "confirmatory-style analysis".**
   - Nested selection does keep fold-v labels out of the parameters.
   - However, the rule family and grid were specified after the Stage 6 cross-fitted results on the same
     development CV were known.
   - There is no held-out confirmation. "Nested development-CV estimate" is more accurate.
   - Conclusion 2 ("the decision layer is the appropriate place …") is a recommendation. Its pilot comparison was
     not re-verified here.
6. **Item 8 and notation.**
   - "This is a selection effect" (GK / Duel decision over-confidence) is asserted without a test. It should read
     "consistent with".
   - "ST-MARKOV-HD\|H5+S+T" (F3 concl. 4) violates the notation standard: S means S-GEO unless another group is named.
     Here S = S-DISC-ZP and T = T-DISC. The tables use the correct bracketed labels.

## Verdict

**PASS WITH LIMITATIONS.**
- **Artefacts.** Every new artefact is complete, valid and isolated from the final test and from its outer fold's
  data.
- **Metrics.** Every reported metric that was re-derived reproduces to floating-point precision: F1 decisions and
  parameters, 96 phase-2 cells, 131 table cells, the calibration diagnostics and the hd estimator. The E1
  correction is right and changes exactly the 6 documented cells.
- **What needs correcting before the reports are cited.**
  - The text contains 11 minor numeric or wording errors.
  - One omission matters scientifically: #1, the temperature-scaled NB counterpart that contradicts "spatial
    information helps".
  - Six statements use causal or confirmatory language that the experiments do not support.
- **Limitations of this audit.**
  - The Gaussian-F4 strict NLLs rest on float64 metadata that cannot be re-derived from the stored float32 files.
  - Bootstrap CIs and the macro-AP values were not reproduced.
