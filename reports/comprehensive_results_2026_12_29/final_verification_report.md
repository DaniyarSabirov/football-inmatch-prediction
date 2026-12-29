# Experiment 11: final independent verification report

Date: 2026-12-29. Task: `actions15_360current_v1`. Development rows: 690,147. Matches: 304. Five match-grouped outer folds.
Scope: the consolidation artefacts of Experiment 11 (F1–F5, X3 storage fix, phase-2 v2 evaluation) and the report
`Comprehensive_Mathematical_Results_v2.0.tex` with its `tables/*.tex`.

**Overall verdict: PASS WITH MINOR CORRECTIONS.**
- Every recomputed number reproduces the stored value: exactly for point estimates, and within Monte-Carlo
  tolerance for bootstrap endpoints.
- 11 text corrections are needed in the report (§10). None of them changes a headline result.

## 1. Method and independence statement

- **Own code.** All recomputations use new numpy/pandas code written for this verification, in the scratch
  directory below. None of it imports `src/experiment11`, `src/unified_benchmark` or any other project evaluator.
  - Rows, labels, folds and match ids come straight from the development manifest parquet
    (`results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet`, 690,147 rows, 304 matches).
  - Stored predictions are read straight from `.npy`, `.npz` and `.parquet` files.
- **Two exceptions, both deliberate:**
  - item 6 calls `src/experiment11/markov_smoothing.InterpolatedChain` once. This is the *implementation under
    test*, compared against hand-computed reference values.
  - item 3 also uses `sklearn.metrics.average_precision_score` as a third-party cross-check.
- **Final test.** The 83 final-test matches and `results/markov_hmm_pilot/split_manifest.json` were not opened.
- **Training.** No model was trained. The only re-optimisation is the R4 coordinate ascent (item 4) and the F3 hd
  refit and inner-CV re-selection (item 6), which is a count model.
- **Precision.** All log computations use float64.
- **Bootstrap.**
  - My own match-level resampling: B = 1000, percentile 2.5/97.5, pooled mean strict NLL per row over the
    resampled rows.
  - It was run twice: with seed 7 (the project seed, same `default_rng(seed).integers(0, G, (B, G))` scheme) and
    with an unrelated seed (20261229 or 99).
  - **Tolerance:** point estimates must agree exactly (≤ 1e-12). With the foreign seed, CI endpoints must lie within
    0.25 × the CI width, which is roughly one bootstrap SD of a 2.5 % quantile at B = 1000.

Scratch scripts (in a temporary directory outside the repository; not published):

| Script | Content |
|---|---|
| `vcommon.py` | loaders, strict NLL, confusion, macro-F1, balanced accuracy, step AP |
| `v1_f4_storage.py`, `v1b_orig.py`, `v1c_scan.py` | item 1 |
| `v2_bootstrap.py` | item 2 (phase 2) |
| `v4_f1_decision.py` | items 4 and 2 (F1 rows) |
| `v5_weighted_ce.py` | item 5 |
| `v6_f3_markov.py` | item 6 |
| `v7_spot.py` | items 3 and 7 |

Outputs are `out_*.csv` and `out_v4_xgb.log` in the same directory.

## 2. Item 1: float32 storage fix and the float64 F4 rerun. **PASS**

**Code and tests.**
- `src/experiment11/storage.py` (`safe_proba_array`) returns float32 only if every positive value is ≥ float32 tiny
  and the relative rounding error is ≤ 2⁻²³; otherwise it returns float64.
- The 5 tests in `tests/test_experiment11_storage.py` pass (`pytest`: 5 passed).
- All four phase-2 writers call it: `f1_inner_oof.py:161`, `f2_rf_temporal.py:79`, `f3_markov_smoothing.py:122`
  and `f4_nb_dedup.py:62`.

**Float64 rerun** (`data/interim/experiment11/f4_nb_f64/`), recomputed against `phase2_v2/phase2_metrics.csv`:

| Cell | dtype | max\|row sum − 1\| | exact zeros (stored / mine) | zeros at true class (stored / mine) | strict NLL stored | strict NLL mine | \|Δ\| | Verdict |
|---|---|---|---|---|---|---|---|---|
| V1-hist | float64 | 1.1e-15 | 0 / 0 | 0 / 0 | 3.897261 | 3.897261 | 0 | PASS |
| V1-hist-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.853323 | 1.853323 | 0 | PASS |
| V1-gauss | float64 | 1.0e-15 | 96 / 96 | 0 / 0 | 4.049438 | 4.049438 | 0 | PASS |
| V1-gauss-T | float64 | 7.8e-16 | 0 / 0 | 0 / 0 | 1.896166 | 1.896166 | 2e-16 | PASS |
| V2-hist | float64 | 1.1e-15 | 0 / 0 | 0 / 0 | 3.440355 | 3.440355 | 0 | PASS |
| V2-hist-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.798462 | 1.798462 | 0 | PASS |
| V2-gauss | float64 | 8.9e-16 | 96 / 96 | 0 / 0 | 3.746374 | 3.746374 | 0 | PASS |
| V2-gauss-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.866251 | 1.866251 | 2e-16 | PASS |
| V3-hist | float64 | 1.0e-15 | 0 / 0 | 0 / 0 | 2.446254 | 2.446254 | 0 | PASS |
| V3-hist-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.629083 | 1.629083 | 0 | PASS |
| V3-gauss | float64 | 1.1e-15 | 26 / 26 | 0 / 0 | 2.731893 | 2.731893 | 0 | PASS |
| V3-gauss-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.709642 | 1.709642 | 0 | PASS |
| NB-joint | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.157943 | 1.157943 | 0 | PASS |
| NB-joint-T | float64 | 8.9e-16 | 0 / 0 | 0 / 0 | 1.157134 | 1.157134 | 0 | PASS |

Accuracy and macro-F1 also agree exactly for all 14 cells.

**Remaining zeros in the Gaussian cells.** The 96 / 96 / 26 exact zeros in the raw Gaussian cells are genuine
*float64* underflows (smallest positive value 4.9e-324). None of them is at the true class, so the strict NLL is
finite. The `-T` (temperature) versions have no zeros.

**Originals preserved.** All 18 variant directories in `data/interim/experiment11/f4_nb/` still hold 5 folds each.
The originals are float32 and confirm the defect:
- V1-gauss: 42,067 zeros, 431 at the true class, strict NLL = ∞;
- V2-gauss: 41,146 zeros, 400 at the true class;
- V3-gauss: 24,130 zeros, 290 at the true class.

**Rerun = pre-cast metadata.** The fold-pooled `outer_strict_nll_float64` stored in the original metadata equals
the rerun exactly (V1-gauss 4.049437961, V3-gauss 2.731893176).

**Subnormal values in the float32 originals.**
- Below float32 tiny: V1-hist 37 values, V2-hist 29 values.
- **V3-hist: 0.** No hist-T cell has any. This bears on the report wording, §10 #4.

**Other float32 artefacts** (written before the fix; files dated 28 Dec up to 29 Dec 00:25, while `storage.py` is
dated 29 Dec 09:42). I scanned all 75 cells of F1 inner, F2 and F3:
- 0 spurious zeros and 0 subnormal values. The smallest positive value is 1.2e-31 (F1 MLP) and 3.3e-27 (F3).
- The only zeros are the genuine RF-orig zeros: for example RF-orig|H1+T has 421,648 zeros, matching phase2.
- Conclusion: the pre-fix float32 artefacts are lossless for scoring.

## 3. Item 2: paired match-bootstrap CIs. **PASS**

| Comparison (stored row) | Point Δ stored | Point Δ mine | CI stored | CI mine, seed 7 | CI mine, other seed | max endpoint dev / CI width | Verdict |
|---|---|---|---|---|---|---|---|
| NB-joint vs NB-η, ΔNLL (#95) | −0.042904 | −0.042904 | [−0.043809, −0.041843] | identical | [−0.043902, −0.041884] | 4.7 % | PASS |
| same, Δ macro-F1 | 0.060943 | 0.060943 | [0.059115, 0.062781] | identical | [0.059147, 0.062787] | 0.9 % | PASS |
| HNB-gauss stored vs V3-gauss f64, ΔNLL (#86) | −1.471308 | −1.471308 | [−1.501838, −1.444259] | identical | [−1.499913, −1.442765] | 3.3 % | PASS |
| same, Δ macro-F1 | 0.019999 | 0.019999 | [0.018952, 0.021198] | identical | [0.018863, 0.021205] | 4.0 % | PASS |
| MARKOV\|H5 stored vs F3 hd, ΔNLL (#42) | −0.012857 | −0.012857 | [−0.013493, −0.012248] | identical | [−0.013510, −0.012230] | 1.5 % | PASS |
| RF-mix H1+T → H1+S+T, ΔNLL (#5) | −0.221154 | −0.221154 | [−0.224177, −0.218400] | identical | [−0.223933, −0.218187] | 4.2 % | PASS |
| F1 XGB\|H5+S+T R1 − R0, Δ macro-F1 | 0.075244 | 0.075244 | [0.073037, 0.077435] | identical | [0.073073, 0.077597] | 3.7 % | PASS |
| F1 XGB\|H5+S+T R4 − R0, Δ macro-F1 | 0.082315 | 0.082315 | [0.080021, 0.084558] | identical | [0.080122, 0.084726] | 3.7 % | PASS |
| F1 MARKOV\|H1 R1 − R0, Δ macro-F1 | 0.069012 | 0.069012 | [0.067595, 0.070375] | identical | [0.067590, 0.070267] | 3.9 % | PASS |
| F1 MARKOV\|H1 R4 − R0, Δ macro-F1 | 0.074875 | 0.074875 | [0.073338, 0.076307] | identical | [0.073234, 0.076355] | 3.5 % | PASS |

- **Other statistics.** For all F1 rows, the Δ balanced-accuracy and Δ accuracy point estimates and CIs also agree:
  identically with seed 7, and within 7 % of the CI width with the other seed.
- **Matches improved.** The share of matches improved agrees exactly in all 4 phase-2 comparisons.
- **Clipping.** The project's bootstrap clips p_true at 1e-300. This is immaterial here: no row has p_true < 1e-300
  in any of the 8 cells.

## 4. Item 3: macro average precision. **PASS**

I wrote my own step AP: one-vs-rest, ties grouped into one threshold, AP = Σ (R_m − R_{m−1}) P_m, then the mean
over the 15 classes. It was cross-checked with `sklearn.metrics.average_precision_score`.

| Cell | Stored | Mine | sklearn | \|Δ\| | Verdict |
|---|---|---|---|---|---|
| HNB-hist\|H5+S V1 (F4, phase2_v2) | 0.159414 | 0.159414 | — | < 1e-6 | PASS |
| HNB-gauss\|H5+S V3 (F4, phase2_v2) | 0.170785 | 0.170785 | — | < 1e-6 | PASS |
| NB-joint (F4, phase2_v2) | 0.202074 | 0.202074 | — | < 1e-6 | PASS |
| MARKOV\|H1 (`behaviour/all_cells_metrics.csv`; heavy ties) | 0.1548223078 | 0.1548223078 | 0.1548223078 | 0 | PASS |
| XGB\|H5+S+T (`behaviour/all_cells_metrics.csv`) | 0.2969210337 | 0.2969210337 | 0.2969210337 | 6e-17 | PASS |

## 5. Item 4: F1 decision layer. **PASS**

### (a) Outer metrics recomputed from the stored outer OOF probabilities

Inputs:
- the stored γ per fold (`f1_selected_parameters.csv`);
- the outer prior π^(v) = the class frequencies of fold ≠ v.

| Cell | Rule | Accuracy (stored / mine) | Macro-F1 (stored / mine) | Balanced accuracy (stored / mine) | Verdict |
|---|---|---|---|---|---|
| XGB\|H5+S+T | R0 | 0.683462 / 0.683462 | 0.236062 / 0.236062 | 0.215757 / 0.215757 | PASS |
| XGB\|H5+S+T | R1 | 0.646054 / 0.646054 | 0.311306 / 0.311306 | 0.343826 / 0.343826 | PASS |
| XGB\|H5+S+T | R2 | 0.388614 / 0.388614 | 0.233975 / 0.233975 | 0.429634 / 0.429634 | PASS |
| XGB\|H5+S+T | R3 | 0.427393 / 0.427393 | 0.245983 / 0.245983 | 0.428939 / 0.428939 | PASS |
| XGB\|H5+S+T | R4 | 0.634066 / 0.634066 | 0.318377 / 0.318377 | 0.337970 / 0.337970 | PASS |
| MARKOV\|H1 | R0 | 0.650466 / 0.650466 | 0.100435 / 0.100435 | 0.118836 / 0.118836 | PASS |
| MARKOV\|H1 | R1 | 0.580391 / 0.580391 | 0.169446 / 0.169446 | 0.227088 / 0.227088 | PASS |
| MARKOV\|H1 | R2 | 0.033751 / 0.033751 | 0.069533 / 0.069533 | 0.260972 / 0.260972 | PASS |
| MARKOV\|H1 | R3 | 0.033984 / 0.033984 | 0.069707 / 0.069707 | 0.261360 / 0.261360 | PASS |
| MARKOV\|H1 | R4 | 0.572735 / 0.572735 | 0.175310 / 0.175310 | 0.227402 / 0.227402 | PASS |

### (b) γ is selected on inner OOF predictions only

**Code** (`scripts/experiment11/f1_decision_layer.py:103–126`):
- γ\* and γ\*\* are argmax over `GAMMA` of the inner macro-F1 / balanced accuracy computed on `Lq`, `yq = y[rid]`
  and the inner priors;
- `rid` is asserted to equal the rows with fold ≠ v (line 108);
- fold v's labels enter only after selection, in the `m = fold == v` block.

**Artefacts** (`data/interim/experiment11/f1_inner/{XGB/H5_S_T, MARKOV/H1}/outer*`). For all 10 cell-folds I
verified:
- row_id = the rows with fold ≠ v exactly;
- no fold-v row is present;
- `inner_fold.npy` equals each row's manifest fold and takes exactly the 4 values ≠ v;
- every `inner_train_class_counts` in `meta.json` equals the class counts of the rows with fold ∉ {v, u}.

**Re-selection from the inner artefacts with my own code:**
- γ\* matches the stored value in 10/10 cell-folds (XGB 0.45 ×5; MARKOV 0.65/0.70/0.70/0.65/0.70);
- γ\*\* matches in 10/10 cell-folds;
- the inner macro-F1 at γ\* and at γ = 0 match to ≤ 1e-16.

**Inner models built only from outer-training data:**
- XGB uses the outer fold's stored rounds, which were selected by Experiment 10's inner CV inside fold v's
  training folds;
- MARKOV uses α from the nested selection table.

**Verdict:** nested. PASS.

### (c) R4 coordinate ascent, rerun with my own implementation

**My implementation** differs from the project's:
- it recomputes a full argmax of S0 + b for every candidate offset (the project uses an incremental runner-up
  shortcut);
- it takes the first grid maximiser, with tolerance 1e-12;
- it uses 3 sweeps over the 15 classes and the 41-point grid on [−3, 3].

It was run for **all 5 folds of both cells**.

| Cell | Folds | Offsets that differ from stored | Inner macro-F1 R4 (stored vs mine) | Outer macro-F1 R4 (stored / mine) | \|Δ\| | Verdict |
|---|---|---|---|---|---|---|
| XGB\|H5+S+T | 0–4 | 0 of 75 | identical (≤ 1e-16) | 0.318377 / 0.318377 | 0 | PASS |
| MARKOV\|H1 | 0–4 | 0 of 75 | identical | 0.175310 / 0.175310 | 0 | PASS |

Per-fold outer macro-F1 for XGB\|H5+S+T is also identical: 0.320966, 0.322220, 0.318270, 0.315321, 0.313414.
No tie-breaking differences occurred.

**Claim "R4 − R1 macro-F1 ranges +0.006 to +0.017 (XGB\|H5+S+T: +0.007)":**
- recomputed from `f1_metrics.csv` over all 14 cells: min +0.0059 (MARKOV/MLR/XGB\|H1), max +0.0166 (MLP\|H1);
- XGB\|H5+S+T: +0.0071.

**PASS** (the reported values are correctly rounded).

## 6. Item 5: prior-adjustment mathematics. **PASS**

**Analytic.** Take the population risk R(q) = Σ_x P(x) Σ_c w_c p(c|x)(−log q(c|x)) over a saturated q(·|x).
- Pointwise, this is a weighted cross-entropy with unnormalised target a_c = w_c p(c|x).
- Gibbs' inequality gives the minimiser q(c|x) = w_c p(c|x) / Σ_k w_k p(k|x).
- Hence q/w ∝ p, and renormalising gives back p.

**Numerical** (`v5_weighted_ce.py`):
- setup: K = 5, 4 discrete inputs, random p, weights in [0.2, 5] normalised to mean 1, BFGS on the logits;
- max |q − w·p/Z| = 4.8e-8;
- max |renormalised q/w − p| = 5.3e-8 (optimiser tolerance).

The report's caveat (exact only for saturated models; not for restricted models, finite data or early stopping) is
correct.

## 7. Item 6: Markov interpolation (F3). **PASS**

**Hand example** (K = 3, contexts e_t, β = 2; training (e_t, y) = (0,0), (0,0), (0,1), (1,2); context 2 unseen):
- p0 = (N_k + β/K)/(N + β) = [0.4444, 0.2778, 0.2778];
- p(·|0) = ([2,1,0] + 2·p0)/5 = [0.5778, 0.3111, 0.1111];
- p(·|1) = ([0,0,1] + 2·p0)/3 = [0.2963, 0.1852, 0.5185];
- p(·|2) = p0.

`InterpolatedChain("hd", 2)` reproduces all values (max |diff| = 1.1e-16).

**Own re-implementation, MARKOV\|H2 hd.** My code is pandas/numpy group counts with levels p0 → e_t → (e_{t−1}, e_t),
using `e_tm1` and `e_t` from the manifest.
- **Inner CV.** Leave one of the 4 training folds out, then the pooled strict NLL over the β grid. It reproduces
  `inner_pooled_strict_nll` in every fold to ≤ 4.4e-16 and selects the same β (20 in all folds).
  This confirms that the hyperparameters came from inner CV on outer-training folds only.
- **Outer refit.** Each fold's strict NLL equals `outer_strict_nll_float64` exactly. Probabilities match the stored
  float32 `.npz` to ≤ 3.0e-8.
- **Pooled outer NLL.** Mine 1.0681494160 vs phase2_v2 `MARKOV|H2 (F3 hd)` 1.0681494160 (|Δ| = 2.5e-11, from the
  float32 storage).

**Other checks.**
- MARKOV\|H5 (F3 hd) strict NLL recomputed in item 2: 1.0540581 = phase2_v2 1.054058.
- The extended grids re-select the same values (β = 200 interior in the extended grid, and so on), so the main-grid
  F3 tables equal the extended-grid results.

## 8. Item 7: spot checks of NB (F4), RF (F2) and seeds (F5). **PASS**

| Claim | Stored | Recomputed | \|Δ\| | Verdict |
|---|---|---|---|---|
| NB\|H5 history η (F4) strict NLL | 1.200847 | 1.2008473 | < 1e-6 | PASS |
| HNB-hist V4ext strict NLL | 1.260826 | 1.260826 | 0 | PASS |
| RF-orig\|H1+T zeros at true class / all zeros | 86 / 421,648 | 86 / 421,648 | 0 | PASS |
| RF-orig\|H1+T macro-F1 | 0.113901 | 0.113901 | 6e-17 | PASS |
| RF-mix\|H1+T / H1+S+T strict NLL | 1.237219 / 1.016066 | 1.2372194 / 1.0160657 | < 1e-6 | PASS |
| MLP\|H5+S+T seed 1 R0 macro-F1 / balanced accuracy (`f1_seed_robustness.csv`) | 0.221024 / 0.205632 | 0.221024 / 0.205632 | ≤ 3e-17 | PASS |
| XGB\|H5+S+T strict NLL | 0.930558 | 0.930558 | 0 | PASS |
| NB-joint selections | (η_H, η_S) = (0.5, 0.1), all folds | meta.json: 0.5 / 0.1, interior of ETA_H and ETA_S_EXT (`f4_nb_dedup.py:42–44`) | — | PASS |

## 9. Item 8: report text (`Comprehensive_Mathematical_Results_v2.0.tex`)

### 9.1 Numeric claims traced

43 prose claims were traced. L = line in the `.tex` file.

| L | Claim | Source and value | Verdict |
|---|---|---|---|
| 29 | 304 matches, 690,147 rows | manifest (own count) | OK |
| 60 | 782,377 observations; 52,956 targets without 360 | `audit_data/rebuild_checks.json` | OK |
| 156 | ΔLL 2.45e-6, max\|Δp\| 2.6e-3 (D13) | `audit_math/documentation_consistency.md:78` | OK |
| 247 | FREQ 1.5962 → 1.1585, gain 0.438 | `hypotheses/information_and_overfitting_report.md:136`; 1.5962 − 1.1585 = 0.4377 | OK; see #5 (L354 says 0.437) |
| 250 | MARKOV H2→H5 gain 0.0009 | phase2_v2: 1.067839 − 1.066915 = 0.00092 | OK |
| 260–262 | C1 0.0060/0.0184/0.0181/0.0144; C2 0.0030/0.0081/0.0064/0.0047; p_Holm 0.016 | `confirmatory_comparisons.csv` (p_raw 0.001998 × 8) | OK |
| 266 | XGB 0.93056; MLP 0.93194; seeds 0.93132–0.93194 | `all_cells_metrics.csv` 0.930558; `neural_seed_variability.csv` 0.931936/0.931607/0.931322 | OK |
| 273 | 410 OOF cells, NLL to 1e-6 | `audit_data/dataset_cv_audit_report.md:22–23` | OK |
| 274 | 31 documentation inconsistencies | `docs/errata_2026-12-28.md` (31 D rows) | OK |
| 275 | 4.5e-13 s | `dataset_cv_audit_report.md:97` | OK |
| 284 | within 0.4 % (H1/H5); 14/15 within 1.4 %; 50/50 0.957 | `behaviour_report.md:50–51` (GK 0.986, 50/50 0.957) | OK |
| 285 | Pass/Carry over-predicted ×1.12–1.48 | `behaviour_report.md:42–43` (1.119 to 1.482) | OK |
| 295–300 | 50 % of errors; 21.1 / 17.4 / 11.3 % | `behaviour_report.md:141–143` (sum 49.8 %) | OK |
| 303–304 | about half rank true second; 3.4 % | `behaviour_report.md:175` (52.2 %, 3.4 %) | OK |
| 316–321 | Carry under-confident (1.084), 50/50 over-confident (0.927); six classes 1.00–1.05; ECE ≤ 0.006 | `calibration/classwise_calibration.csv`, `bootstrap_main_cell.csv` | OK |
| 322 | ΣRES 0.18 → 0.26; ΣREL about 1e-4 | `classwise_calibration.csv`: 0.1824 → 0.2616; REL 7e-5–1e-4 | OK |
| 325–326 | NB/HNB slopes down to 0.43; RF-mix 1.13–1.46 | same file: 0.432 (HNB-hist-T), 0.441 (NB); 1.129–1.456 | OK |
| 354 | 0.437 nats, 66 %, 0.376, 0.185, 71 % | `information_and_overfitting_report.md:148–156`; `root_cause_assessment.md:94–102` | OK, but see #5 |
| 358 | train–validation gaps 0.010 / 0.066 | `information_and_overfitting_report.md:196–198` (0.0104, 0.0662) | OK |
| 361 | halving costs +0.011 | same file, line 231 (+0.0107) | OK |
| 370–372 | −0.0002 [−0.0020, +0.0014]; +0.0067; ±0.004 | `pilot/pilot_report.md:78, 61, 163–170` | OK |
| 378 | 14 cells, 280 inner fits | 14 × 5 × 4 = 280 | OK |
| 388 | R1 +0.063 to +0.093; accuracy cost 0.037–0.070; 0.236 → 0.311; γ\* = 0.45 in all folds; 73 % Pass+Carry | `f1_bootstrap_vs_argmax.csv` (0.0632–0.0934; −0.0368 to −0.0701); `f1_metrics.csv` (0.733); `f1_selected_parameters.csv` | OK (verified in item 4) |
| 389 | R3 balanced accuracy 0.43; 48 % of decisions at precision 0.11 | `f1_frequency_groups.csv`: infrequent predicted share 0.482, precision 0.1115 | OK numerically; see #8 |
| 390 | R4 − R1 +0.006 to +0.017 (XGB +0.007) | item 4 | OK |
| 391 | optimism 0.001 (R1) | `f1_inner_vs_outer.csv`: mean 0.00117 | OK |
| 392 | recall 0.48–0.63 under R2/R3 | `f1_per_class.csv`, XGB\|H5+S+T: 0.479–0.633 | OK |
| 401 | RF-mix H1+T +0.079 [0.078, 0.080], every match worse | phase2_v2 #3: 0.0786 [0.0776, 0.0797]; share improved 0 | OK |
| 402 | RF-mix H2→H5 +0.0135 [0.0131, 0.0138]; +0.0094 | `information_and_overfitting_report.md:251–252` | OK |
| 403 | T at H2/H5 −0.017 to −0.019 | phase2_v2 #21, #39 (−0.0173, −0.0191) | OK |
| 428 | hd at H5 −0.013 to −0.025; H1/H2 \|Δ\| ≤ 0.0011 | phase2_v2 #42/45/48/51; max \|Δ\| at H1/H2 = 0.00108 | OK |
| 430 | tuned hard recovers 51–77 % | (hard − stored)/(hd − stored) at H5: 76.6 / 55.6 / 76.9 / 51.4 % | OK |
| 432 | T-MARKOV hard_ext H1 n_min = 2000; effect < 1e-4 | `phase2_v2/f3_selected.csv` (per-fold Δ ≈ 3–8e-5) | OK |
| 433 | "best count chain" ST-MARKOV-HD\|H5 1.0104 | ST-MARKOV\|H2 (F3 hd) = **1.010127** < H5 1.010378 | **MISMATCH**, #1 |
| 456 | η_H\* = 0.6 alone; 0.5 jointly | `f4_selected.csv` (NB-eta 0.6 ×5); NB-joint meta 0.5 | OK |
| 458 | (0.5, 0.1), interior, all folds | NB-joint meta.json; grids in `f4_nb_dedup.py:40–44` | OK |
| 460 | −0.0429 [−0.0438, −0.0418]; −T −0.0419 [−0.0429, −0.0408] | phase2_v2 #95, #103; recomputed in item 2 | OK numerically; see #6 |
| 461 | NB-joint-T 1.1571 vs NB\|H1 1.1585: −0.0014 [−0.0035, +0.0008] | phase2_v2 #105 | OK |
| 464 | MLR 1.0270, XGB 0.9387 at H5+S | `confirmatory_comparisons.csv` baselines | OK |
| 471 | seed range: macro-F1 ≤ 0.0026, balanced accuracy 0.0064 | `f1_seed_robustness.csv`: macro-F1 range R0 0.0021, R1 0.0026, **R2 0.0069, R3 0.0035**, R4 0.0009; balanced-accuracy max 0.0064 (R1) | **PARTIAL**, #3 |
| 472 | MLP/LSTM seeds differ 0.0006–0.0011 | `neural_seed_variability.csv` (MLP 0.00061, LSTM 0.00112) | OK |
| 481 | HNB improved "up to −2.87 nats raw" | NB-joint vs stored HNB = **−2.9724** (#96), in the same table row | **MISMATCH**, #2 |
| 482–484 | R1 +0.063 to +0.093, accuracy −0.037 to −0.070; RF −0.017 to −0.019 and +0.079 | as above | OK |
| 499–503 | X3: six Gaussian cells; "three histogram cells"; "no zeros, no subnormals" | subnormals only in V1-hist (37) and V2-hist (29), none in V3-hist; 12 V-cells + 2 NB-joint rerun; RF-orig has genuine zeros | **PARTIAL**, #4 |
| 533 | inner re-train bitwise identical (MARKOV\|H5, XGB\|H5, MLP\|H1, fold 0) | `logs/consolidation_inner_repro.out` ("bitwise True max\|d\| 0.0" ×3) | OK |

**Tables.** 5 generated tables were spot-checked against their CSVs; all values agree to the printed precision:
`f3.tex` (all 12 rows), `f4_cmp.tex`, `f1_metrics.tex`, `f1_gamma.tex` and `rf.tex`.

### 9.2 Wording checks

**(a) Causal claims without an isolating experiment.**
- L301: "These reflect the uncertainty between the team's own next action and an opponent's pressure." This is an
  interpretation with no isolating test, so it should read "are consistent with".
- L363: "Data-limited, not overfitted". The source (`information_and_overfitting_report.md:235`) says "signature
  of"; the report should read "consistent with a data-limited rather than an overfitted model".
- L429 ("attributable to the estimator") is acceptable: F3 changes only the estimator on identical rows and folds,
  which isolates it.
- L286 ("the distortion lies in the decision rule") is acceptable: F1 changes only the decision rule with the
  probabilities fixed and restores the class mix.
- L457 and L401 correctly say "consistent with".

**(b) Exploratory results presented as confirmatory.**
- None found. The F2–F5 sections carry the exploratory or nested dev-CV labels, and only Experiment 10 is labelled
  confirmatory.
- L460 is presented as resolving a question cleanly, but the comparison is confounded (see #6).

**(c) Log-loss differences called "accuracy".** None. L78 correctly states that exp(ΔL) is not an accuracy.

**(d) Notation.**
- No "order-(w−1)" anywhere; L129 says "maximum order w".
- No use of the event index as "time"; Δτ is defined correctly (L55).
- The "-T" suffix means temperature for NB/HNB. This clashes with the "+T = physical-time" convention, but L145
  explicitly disambiguates it, so it is acceptable.

**(e) Final-test results.** None. L29, L272 and L512 mention the final test only as never loaded or as requiring
approval.

### 9.3 Non-text observations (no report change required)

**`f4_cmp.tex` lines 19 and 27, "spatial evidence at weight eta(-T)".** The raw and `-T` rows use different
references, built in `scripts/experiment11/evaluate_phase2.py:188`:
- raw: NB\|H5 stored, η_H = 1, giving −0.0202;
- `-T`: NB-T\|H5 history-η, η_H = 0.6, giving +0.0202.

So the two rows are not mirror comparisons, and the table caption ("vs the stored 40-column cell unless stated")
does not state either reference. I recommend either adding a reference note to those two rows or dropping the `-T`
row. The prose does not cite these numbers.

**Pre-fix storage.** The F1 inner, F2 and F3 artefacts predate `storage.py`. They are float32 but verified lossless
(item 1). Two docstrings still say "proba.npy (float32)": `f1_inner_oof.py:15` and `f4_nb_dedup.py:17`. This is
cosmetic.

**Historical-document wording.** Decision log #26 (`decision_log.md:33`) and errata X3 (`docs/errata_2026-12-28.md:85`)
say the "V1–V3 hist cells hold subnormal values". V3-hist holds none. This should be corrected only through a future
errata entry, not by editing these documents.

## 10. Required corrections (report `.tex`)

1. **L433.** "The best count chain (ST-MARKOV-HD$|$H5+S-DISC-ZP+T-DISC, 1.0104)"
   → "The best count chains (ST-MARKOV-HD at H2, 1.0101, and at H5, 1.0104; H2→H5 +0.0003 [−0.0002, +0.0007])".
   Reason: phase2_v2 `ST-MARKOV|H2+S-DISC-ZP+T-DISC (F3 hd)` = 1.010127 < 1.010378.
2. **L481.** "up to $-2.87$ nats raw" → "up to $-2.97$ nats raw (NB-joint; V4 $-2.87$)".
   Reason: phase2_v2 #96 is −2.9724.
3. **L471.** "macro-F1 $\le0.0026$, balanced accuracy 0.0064"
   → "macro-F1 $\le0.0026$ for R0, R1 and R4 (R2 0.0069, R3 0.0035); balanced accuracy $\le0.0064$".
   Reason: `f1_seed_robustness.csv`. The ">10×" statement stays true (0.08/0.0069 ≈ 12).
4. **L499–503.**
   - L499: "put histogram-NB values into the subnormal range" → "put 37 (V1-hist) and 29 (V2-hist) histogram-NB
     values into the float32 subnormal range".
   - L502: "The six affected F4 Gaussian cells and the three histogram cells were re-run in float64" → "All twelve
     F4 V1–V3 cells (including the six affected Gaussian cells and the two affected histogram cells) and NB-joint
     were run in float64".
   - L503: "(no zeros, no subnormals)" → "(no spurious zeros, no subnormals; RF-orig zeros are genuine)".
5. **L354.** "worth 0.437 nats" → "worth 0.438 nats" (1.5962 − 1.1585 = 0.4377), matching L247.
6. **L460.** "adding the spatial block helps NB both raw ($-0.0429$ … vs NB-$\eta$)" → "NB-joint is better than
   NB-$\eta$ raw ($-0.0429$ …) and temperature-scaled (…); this comparison also re-tunes $\eta_H$ (0.6→0.5) and uses
   the HNB-hist $\alpha$ (3.0 instead of 0.3–1.0), so it is not a pure spatial-block effect".
   Reason: `f4_selected.csv` (NB-eta α 0.3/1.0, η 0.6) versus NB-joint meta (α 3.0, η_H 0.5).
7. **L498.** "replaced by explicit row- and column-wise markers" → "removed; row- and column-wise bests are listed in
   the source files". This matches L228 and the caption of `tables/unified_A.tex`, which have no markers.
8. **L389.** "R3 maximises balanced accuracy (0.43)" → "R2 and R3 give the highest balanced accuracy (≈0.43; R3 is
   the Bayes rule for balanced accuracy under calibration)".
   Reason: for XGB\|H5+S+T, R2 0.4296 > R3 0.4289.
9. **L301.** "These reflect the uncertainty…" → "These are consistent with uncertainty…".
10. **L363.** "Data-limited, not overfitted" → "Consistent with a data-limited rather than an overfitted model".
11. **Optional (table).** Add the reference cell to `f4_cmp.tex` rows 19 and 27 (see §9.3), in
    `reports/comprehensive_results_2026_12_29/scripts/build_tables.py`.

## 11. Verdict summary

| Item | Verdict |
|---|---|
| 1. Float32 storage fix and the float64 F4 rerun | PASS |
| 2. Paired match bootstrap (4 phase-2 + 4 F1 rows) | PASS (exact with seed 7; ≤ 4.7 % of CI width with another seed) |
| 3. Macro-AP (5 cells, own code and sklearn) | PASS |
| 4. F1 decision layer: (a) metrics, (b) nesting, (c) R4 rerun on all folds of 2 cells; R4−R1 claim | PASS (R4 \|Δ\| = 0) |
| 5. Weighted-CE prior-correction mathematics | PASS |
| 6. F3 hd formula, inner-CV selection, outer NLL | PASS |
| 7. F4 / F2 / F5 spot checks | PASS |
| 8. Report text (43 claims) | PARTIAL: 2 mismatches, 2 partial, 6 wording issues (§10) |
| **Overall** | **PASS WITH MINOR CORRECTIONS** |
