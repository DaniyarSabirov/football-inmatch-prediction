# Independent reconstruction of the evaluation code (audit, 2026-12-28)

Scope: evaluation code only, reconstructed from source code. No `docs/*.md`, `results/**/*.md` or report
prose was read while reconstructing. No repository file other than this report was created or modified. No
final-test data was touched. One results CSV (numbers only) was read to confirm finding F1
(`results/unified_benchmark_audit_2026-12-07/statistical_comparison.csv`).

Toy check script and its output (outside the repository):
`toy_eval_check.py`, `toy_eval_check_output.txt` (temporary directory; not published). Environment: scikit-learn 1.9.0, numpy 2.4.6.

Class indices below are 0-based code ids (c = id + 1); Shot = `SHOT = CLASSES.index("Shot")`
(`src/unified_benchmark/registry.py:32`).

Evaluator lineage (verified by imports):

| Evaluator | File | Used by |
|---|---|---|
| U (unified) | `src/unified_benchmark/evaluation.py` | unified benchmark (`scripts/unified_benchmark/evaluate_all.py`), Exp 8, 9, 10 (all import it unchanged) |
| V2 | `src/sequence_models/evaluation_v2.py` (+ `xgboost_experiment.evaluate_models`, `canonical_baselines`) | Exp 2, 3, canonical baselines, Exp 4–7 |
| M (legacy) | `src/sequence_models/metrics.py` | Exp 1 (`src/sequence_models/experiment.py:301`) |
| Exp 8 calibration / Holm | `scripts/spatial_experiment8/evaluate.py:56-100` | Exp 8, 9, 10 (imported) |
| Exp 10 inference | `scripts/temporal_experiment10/evaluate_pilot.py:61-84`, `evaluate_10c.py` | Exp 10B / 10C |

---

## 1. Strict log loss

- Formula: `nll_rows = -log p_{i,y_i}` under `np.errstate(divide="ignore")` (`src/unified_benchmark/evaluation.py:69-71`).
  Natural log; the evaluator records `"log_base": "e"` (`:122`).
- Aggregation: `strict_nll = mean over all rows` (`:123`), i.e. **pooled mean nats per row over all 690,147
  out-of-fold rows**, not a mean of fold means. Fold-level values are separate calls of `evaluate` on
  `fold == k` subsets (Exp 8 `scripts/spatial_experiment8/evaluate.py:161-165`; Exp 9 `evaluate.py:165-170`;
  unified `evaluate_all.py:200-204`); Exp 10 `fold_deltas` are differences of per-fold means
  (`evaluate_10c.py:115,173`). Total log-likelihood `strict_total_loglik = -sum` (`:123`).
- p_true = 0: `-log 0 = +inf`, so the mean is `+inf` (never clipped). The count of rows with a zero
  true-class probability is reported as `n_true_class_zero` (`:124`) and the count of all exact zero entries
  as `n_zero_entries` (`check_probabilities`, `:61`).
- V2: `log_loss_sum` (`evaluation_v2.py:73-75`) divided by n (`:84`) — same definition, also `+inf`.
  M: `log_loss` (`metrics.py:50-53`), same.

## 2. Clipped log loss

- `clipped_nll_rows = -log(clip(p_{i,y_i}, eps, 1 - eps))` (`evaluation.py:74-75`), `eps = EPS64 =
  np.finfo(float64).eps ≈ 2.22e-16` (`:41`). **Clip only, no renormalisation**; only the true-class entry is
  clipped. This is the scikit-learn 1.9 `log_loss` convention: the toy check gives identical values
  (6.677010239141553 for both).
- A separate clip-then-renormalise operator exists: `clip_renormalize(p, eps) = max(p, eps)/sum_j max(p_j, eps)`
  (`:78-81`). It is used only in the unified benchmark's clipping-sensitivity table with eps in
  {1e-15, 1e-12, 1e-9, 1e-6, 1e-4}, next to the clip-only value (`scripts/unified_benchmark/evaluate_all.py:126-133`).
- V2/M have no clipped loss. In the comprehensive-report master table, historical experiments (canonical
  baselines, Exp 5–7) get `clipped_nll := strict log loss` when finite, NaN otherwise
  (`reports/comprehensive_results_2026_12_16/scripts/build_master_results.py:95`), so it is not recomputed by
  clipping. It equals the clipped value exactly only if no true-class probability is below 2.2e-16.

## 3. Brier score

- `brier_rows = sum_k p_ik^2 - 2 p_{i,y_i} + 1 = sum_k (p_ik - 1[y_i = k])^2` (`evaluation.py:84-86`); headline
  `brier = mean over rows` (unscaled, range [0, 2]) (`:126`). `brier_scaled_by_K = brier / 15` is stored
  separately (`:126`). Same definition in V2 (`evaluation_v2.py:78-80,84`) and M (`metrics.py:56-59`).
- No classwise Brier decomposition (and no reliability/resolution decomposition) is implemented anywhere in
  `src/` or `scripts/` (grep of `brier` together with `class` finds none outside Exp 11).

## 4. ECE / calibration

All variants are equal-width; one equal-mass variant exists (Exp 10, diagnostic). Top-label ECE =
sum_b (n_b/n) |acc_b − conf_b| = |sum_b (sum hits − sum conf)| / n in every implementation.

| Implementation | Bins | Edge convention | Top-label | Classwise | Used by |
|---|---|---|---|---|---|
| `evaluation_v2.calibration` (`evaluation_v2.py:30,87-117`) | 10 | `np.digitize(right=False)` → [a,b), p = 1 clipped to last bin (`:95,107`) | yes `top_label_ece` | yes: mean over classes of the per-class ECE of p_k vs 1[y=k] (Kull et al.) (`:94-101,112`); plus calibration-in-the-large p̄_k − ȳ_k (`:113-115`) | Exp 2, 3, canonical baselines, Exp 4–7 (`xgboost_experiment.py:302,307`; `canonical_baselines.py:222-226`) |
| `scripts/unified_benchmark/calibration_summary.py:26-33` | 15 | `floor(15·conf)`, capped at 14 → [a,b) | yes `ece_top_label_15bins` | Shot only, 10 bins, floor (`:52-57`), reliability table without an ECE value | unified history-only benchmark |
| `scripts/spatial_experiment8/evaluate.py:56-84` | 15 | `np.digitize(right=True)` → (a,b], first bin [0, 1/15] (`:61,74`) | yes `ece_top`, `mce_top` | yes `classwise_ece_mean` (mean over 15 classes), same binning | Exp 8, Exp 9 (`evaluate.py:40,147`), Exp 10 pilot and 10C (`evaluate_pilot.py:36,127`; `evaluate_10c.py:33,102`) |
| `evaluate_10c.py:118-126` | 15 | `digitize(right=True)` (as Exp 8) | per bootstrap replicate from per-match bin sums | – | Exp 10 paired ECE differences |
| `evaluate_10c.py:128-131` | 15 | equal-mass: quantile edges, `searchsorted(side="right")` | `ece_top_adaptive` | – | Exp 10 (diagnostic only) |

Toy check: two rows with confidences 0.6 (hit) and 0.62 (miss): floor and [a,b) put both rows in bin 9 →
ECE 0.11; (a,b] puts 0.6 in bin 8 → ECE 0.51. On the exact grid values k/15, floor and left-closed digitize
agree for all k; right-closed shifts each grid value down by one bin. The difference affects only
confidences exactly on a k/15 edge (0.2, 0.4, 0.6, 0.8, 1/3, 2/3, …). Those values are common in count-based
models (Markov, NB, RF), so the same predictions can give different ECE in the unified benchmark and in
Exp 8–10. The repository's own read-only check exists
(`reports/comprehensive_results_2026_12_16/scripts/verify_ece_conventions.py`).

No recalibration is applied in any evaluator. For the fitted or diagnostic temperature, see §8.

## 5. Decision and ranking metrics

- Decisions: `argmax` with ties going to the lowest id (`evaluation.py:89-90`; V2 uses the same).
- Accuracy: mean(argmax == y) (`:127`).
- Per-class precision/recall/F1 from the confusion matrix; 0/0 → 0 (sklearn `zero_division=0`)
  (`:97-104`). A never-predicted class gets precision 0 and `precision_defined = False` (`:102,108`). Toy:
  class 1 (present, never predicted) has precision 0.0 and `precision_defined = False`.
- **Macro-F1 = mean over the fixed 15-class universe** (`:128`), including classes absent from y and from
  the predictions (F1 = 0). This equals sklearn `f1_score(labels=range(15), average="macro", zero_division=0)`.
  sklearn's default (labels = classes in y ∪ predictions) is not used. Toy: 0.21111 (repo, V2, M and sklearn
  with `labels=15`) versus 0.63333 (sklearn default labels). V2 (`evaluation_v2.py:49`) and M
  (`metrics.py:72`, `labels` fixed) are the same. In bootstrap replicates, macro-F1 also uses 15 classes
  (`evaluation.py:171-173`).
- Weighted-F1 = sum_k F1_k N_k / N (`:128`) = sklearn weighted with labels fixed (toy: 0.638889, both).
- Balanced accuracy: **not in the unified evaluator U** (so not reported by Exp 8–10). It is implemented in
  V2 (`evaluation_v2.py:46,51`, mean recall over classes present in y) and M (`metrics.py:82-84`, sklearn
  `balanced_accuracy_score`; the `n_classes` argument is ignored). Toy: 0.7 for both and for sklearn.
- Per-class AP: sklearn `average_precision_score(y == k, p[:, k])`, one-vs-rest on the pooled out-of-fold
  probability column; NaN if class k is absent (`evaluation.py:105`). Step-wise AP over distinct thresholds,
  not the trapezoidal area.
- Macro AP = `nanmean` over classes present (`:132`). Shot AP = AP of the Shot column (`:129`).
- Own fast AP implementations, equal to sklearn with ties grouped and optional weights:
  `xgboost_experiment.weighted_average_precision` (`src/sequence_models/xgboost_experiment.py:266-284`,
  Exp 5–7) and `evaluate_pilot._weighted_ap_sorted` (`scripts/temporal_experiment10/evaluate_pilot.py:77-84`,
  bootstrap Shot AP with weights = match multiplicities). The pilot raises an error if the fast AP differs
  from sklearn by more than 1e-10 on 10 replicates (`:95-96,142-143`). 10C only stores the difference for
  replicate 0 (`evaluate_10c.py:114`, `summary.json` field `max_fast_shot_ap_check`) and does not raise.
- Toy: per-class AP {0: 1.0, 1: 0.166667, 2: 1.0, 3: 1.0, 5: 1.0}, macro AP 0.833333. Hand computation,
  repo and sklearn agree.

## 6. Paired match-level bootstrap

Common core (U):
- Resampling unit: match (304). Multiplicities `default_rng(7)`, B rows of
  `bincount(integers(0, M, M))` (`evaluation.py:154-158`). The draws are identical for every model and
  comparison (same seed), so the comparisons are paired. V2 `bootstrap_multiplicities` is the same
  (`evaluation_v2.py:138-141`). M `match_bootstrap` uses `rng.choice(unique, replace=True)`
  (`metrics.py:129`), which gives the same draws (verified: `choice == integers` for seed 7, M = 304).
- Replicate statistic: **event-weighted pooled ratio** sum_m a_m S_m / sum_m a_m N_m from per-match sums
  (`evaluation.py:139-151,161-173`). Strict replicate = +inf if any drawn match contains a zero true-class
  row (`:164`; no 0·inf). Accuracy, F1 and weighted-F1 are recomputed from the summed confusion matrices.
  The paired difference is metric(A) − metric(B) per replicate. The point estimate is the full-sample
  difference (multiplicity vector of ones; Exp 8 `src/spatial_experiment8/evaluation.py:101-106`, Exp 9
  `scripts/unified_spatial_experiment9/evaluate.py:101-109`).
- CI: percentile, numpy-"linear" interpolation (`evaluation.py:176-189`); 95% everywhere, plus 90% in
  Exp 10 (`evaluate_10c.py:159-160`).
- A match-weighted (mean of per-match means) difference and the share of matches improved are reported
  descriptively (Exp 8 `evaluation.py:115-118`; Exp 9 `evaluate.py:115-120`, NaN if any zero row;
  Exp 10 `evaluate_10c.py:168-174`, unguarded).

Per experiment:

| Item | Exp 8 | Exp 9 | Exp 10 (pilot / 10C) | Unified benchmark | Exp 5–7 (V2) |
|---|---|---|---|---|---|
| B, seed | 1000, 7 (`evaluate.py:106,225`) | 1000, 7 (`:235,427`) | 1000, 7 (`evaluate_10c.py:43`) | 1000, 7 (`evaluate_all.py:265`) | from config (1000, 7) |
| p-value | 2·min(mean(d≤0), mean(d≥0)) (`evaluation.py:112-113`) | same (`evaluate.py:113`) | **2·min((1+#d≤0)/(B+1), (1+#d≥0)/(B+1))** (`evaluate_pilot.py:61-63`) | none (CI only) | none |
| Multiplicity | Holm over C1–C3 within each family, only if all 3 exist (`evaluate.py:233-240`) | Holm over the "holm_family" kind = D_spatial for {MLP, LSTM, RF-mix, HNB-hist} × w ∈ {1,2,5} (12 tests), p NaN → 1 (`:50,71,250-255`) | 10C: Holm over the 8 confirmatory tests (`evaluate_10c.py:293-296`); pilot: Bonferroni bound min(1, 8p) (`evaluate_pilot.py:172`) | none | none |
| Practical relevance | – | – | δ = 0.002 nats: "practically relevant" iff Holm p < 0.05, Δ > 0 and the **unadjusted** 95% CI lower bound > δ; "equivalent" iff the 90% CI lies in (−δ, δ); sensitivity δ ∈ {0.001, 0.002, 0.005, 0.010} (`evaluate_10c.py:43,180-190,300-307`) | – | – |
| Non-finite d | CI = NaN (`evaluation.py:107`) | CI and p NaN (`evaluate.py:110-114`) | row marked "non-finite replicate" (`evaluate_10c.py:158-164`) | inf kept, see F1 | `nanpercentile` (`xgboost_experiment.py:357`; `evaluation_v2.py:175-180`) |

Holm (`scripts/spatial_experiment8/evaluate.py:93-100`) is the standard step-down with a running maximum and
a cap at 1. Ties are order-independent, so the unstable argsort does not matter. The independent
re-implementation in `reports/.../verify_a6_inference.py:57-60` is the same.

## 7. Probability validation

`check_probabilities` (`evaluation.py:48-62`): requires shape (n, 15) and all values finite (NaN/inf →
error), rejects any value < 0, and requires max_i |sum_k p_ik − 1| ≤ tol = 1e-9 (error otherwise). It
returns `max_row_sum_deviation`, `n_zero_entries` and `min_positive_probability`. Zeros are allowed and
counted. It is called by every `evaluate` call and by the checkpoint assembler (Exp 8
`src/spatial_experiment8/evaluation.py:83`). V2 `validate_probabilities` (`metrics.py:39-47`) and
`xgboost_experiment.check_probabilities` (`:262-263`) perform the same tests with a tolerance of 1e-9.

## 8. Cost-sensitive decisions and other reweighting/calibration code

**Experiment 2 decision layer** (`src/sequence_models/cost_sensitive.py`; config
`configs/markov_hmm_cost_sensitive_v2.yaml:64-75`):
- Priors π_k = (N_k + 1)/(N + K), Laplace-smoothed, computed from the **training-fold** evaluation targets
  only (`cost_sensitive.py:63-66`; per fold in `experiment_v2.py:370-373`).
- Miss cost m_k = min(cap, (π_max/π_k)^γ) (`:69-70`). Cost matrix C[a,k] = m_k + f for a ≠ k and C[k,k] = 0,
  with a scalar false-alarm cost f (`:73-79`). Unit: m of the most frequent class = 1 (if not capped). No
  further normalisation.
- Rule: Bayes risk minimisation â = argmin_a sum_k C[a,k] p_k, with ties within 1e-12·max(1,|R|) going to
  the lowest id (`:91-101`). Algebraically R(a) = sum_k (m_k+f) p_k − (m_a+f) p_a, so â = argmax_a (m_a+f) p_a.
  Toy check: identical decisions for uniform, moderate and moderate with f = 0.7. With f scalar, f does
  change the rule unless m is uniform.
- Schemes: uniform (γ 0, cap 1 = argmax), moderate (γ 0.5, cap 5), strong (γ 1, cap 20). "Tuned": γ from the
  grid {0, 0.25, 0.5, 0.75, 1}, cap 20, chosen to maximise pooled macro-F1 on **Tier A** out-of-fold
  predictions (ties → smaller γ) and applied unchanged to Tier B (`experiment_v2.py:398-406,466-468`).
  Probabilities are never changed, so log loss, Brier and ECE are not affected.
- Approach B (class-weighted training) is only a demonstration: `prior_shifted` q ∝ w p (`:113-116`),
  compared with Approach A in `experiment_v2.py:601-626` (decision agreement, log loss/Brier/CITL of q).
- Experiment 3 (`src/sequence_models/v3_experiment.py`): Shot-specific cost matrix (moderate scheme, Shot
  miss cost × λ, `:133-139`) with Bayes decisions (`:142-147`); one-vs-rest Shot threshold for a
  false-positive budget per 1,000 rows, fixed on Tier A and applied to Tier B (`:170-177,226-231`).

**Other calibration and smoothing implementations** (none of them is applied by an evaluator):

| What | Where | Fitted on | Experiment |
|---|---|---|---|
| Temperature scaling of HNB, softmax(z/T), T ∈ [0.01, 1000] | `scripts/unified_spatial_experiment9/run_worker.py:123-132,157-166` | inner-CV predictions (training only) | Exp 9 HNB-hist-T, HNB-gauss-T |
| Diagnostic temperature κ = argmin NLL of softmax(log p/κ), κ ∈ [e^−1, e]; 200k-row subsample (seed 0); p clipped to 1e-300 | `evaluate_10c.py:133,136-146` | **evaluation out-of-fold rows** (in-sample diagnostic, "not used for any decision") | Exp 10 (reported only) |
| RF prior mixture (1−λ) p_RF + λ π, λ chosen by OOB | `src/unified_spatial_experiment9/models_rf.py:14,113,122-123`; `run_worker.py:285` | training rows | Exp 9 RF-mix |
| RF remedies: uniform/prior mixture, leaf Dirichlet/Laplace | `scripts/unified_benchmark/rf_remedies.py:6-7,49,138-151`; `rf_mixture_grid_extension.py:45-56` | inner CV | unified benchmark |
| `sample_weight` in MLR | `src/sequence_models/logistic.py:68-89,132-166` | de-duplicated rows weighted by their multiplicity (equivalent fit, **not** class weighting) | Exp 4/6A, unified |
| `class_weight` | RF required to be `None` (`random_forest_h5_experiment.py:84`); MLR asserts `class_weight is None` (`scripts/run_logistic_h5_experiment6a.py:259`) | – | – |

No Platt scaling, isotonic regression, vector or matrix scaling, `CalibratedClassifierCV` or post-hoc
prior correction exists in `src/` or `scripts/` (Exp 11 directories excluded).

## 9. Inconsistencies and findings

| # | Finding | Classification |
|---|---|---|
| F1 | `percentile_interval` (`evaluation.py:185-186`) returns **+inf whenever the upper order statistic is non-finite, including −inf**. In `evaluate_all.py:299-307`, d = finite − inf = −inf is kept. Result: inverted intervals in `statistical_comparison.csv`, e.g. `RF|H5 reselect_mix1e-6` vs `RF|H5`: ci95 = (+inf, −0.01883), which should be (−inf, −0.01883). Rows 444/456/468/480 show (+inf, small positive) in the same way. `ci_excludes_zero` is False for row 492 (should be True). Affects only strict-NLL comparisons against an infinite reference in the unified benchmark. Exp 8–10 compute CIs only when all replicates are finite, so they are not affected. | implementation inconsistency (minor; descriptive table) |
| F2 | ECE binning differs: V2 uses 10 bins [a,b) (Exp 2–7, canonical baselines); the unified benchmark uses 15 bins floor = [a,b); Exp 8–10 use 15 bins (a,b]. Values differ for confidences on k/15 edges, typical for count models (§4 toy). | documentation-relevant inconsistency |
| F3 | `build_master_results.py:99` notes "ECE: experiment-specific evaluator (top-label, 15 bins)" for canonical baselines and Exp 5–7, but these used V2 with 10 bins. `ECE_CONV` in the same script (`:319-326`) correctly says 10 bins. | documentation-relevant inconsistency (report script) |
| F4 | Bootstrap p-value: Exp 8/9 use 2·min(share ≤ 0, share ≥ 0) (can be 0), Exp 10 uses the (1+#)/(B+1) version (minimum ≈ 0.002). | documentation-relevant inconsistency |
| F5 | Multiplicity families differ by experiment (Exp 8: 3 per family; Exp 9: 12; Exp 10: 8). The Exp 10 practical-relevance rule uses the unadjusted 95% CI together with a Holm-adjusted p. | documentation-relevant (correct as coded) |
| F6 | Historical `clipped_nll` in the master table is the strict value, not a recomputed clipped value (`build_master_results.py:95`). | documentation-relevant |
| F7 | V2 matrix-product bootstrap: 0·inf = NaN for per-match log-loss sums of +inf (`evaluation_v2.py:126,147`), so Exp 7 RF strict CIs are NaN (`nanpercentile`). Already documented by the repository check `scripts/verify_random_forest_h5_experiment7.py:693-700`. U fixes this (`evaluation.py:147-148,164`). | correct and verified (historical; known) |
| F8 | Balanced accuracy exists in V2/M but not in U, so it is unavailable for Exp 8–10. V2 averages recall over classes **present**, whereas macro-F1 averages over all 15. | documentation-relevant |
| F9 | Exp 10 `match_weighted_delta` (`evaluate_10c.py:168-171`) and Exp 8 `match_weighted_nll_diff` use `nll_finite` without a zero guard (Exp 9 has one). This is harmless if no zeros (it is reported next to `n_true_class_zero`). | implementation inconsistency (latent) |
| F10 | 10C does not enforce the fast-AP vs sklearn check (stores only replicate 0); the pilot enforces 1e-10 on 10 replicates. | implementation inconsistency (minor) |
| F11 | AP and macro-F1 are computed on pooled out-of-fold scores from 5 different fold models (cross-fold ranking pooled). | documentation-relevant |
| F12 | Strict/clipped NLL, Brier, accuracy, macro-/weighted-F1 (15-class universe, zero_division=0), AP, Holm and the percentile interval for finite replicates match the hand and sklearn computations. | correct and verified |

No mathematical error was found in the metric definitions themselves. F1 is an implementation error in the
handling of −inf in the interval helper.

## 10. Toy numerical check (6 rows × 15 classes)

Construction: y = [0, 1, 5, 2, 5, 3]. Row 1 has p_true = 0 exactly (class 1 is present but never
predicted). Row 2 has Shot confidence 0.6 on a 15-bin edge. Rows sum to 1 within 2.2e-16. Argmax decisions
are [0, 0, 5, 2, 0, 3].

| Quantity | Hand (numpy) | Repository | sklearn |
|---|---|---|---|
| strict LL | inf | U inf, `n_true_class_zero` = 1, `n_zero_entries` = 1; V2 inf; M inf | – |
| clipped LL (eps64, clip only) | 6.677010239141553 | U 6.677010239141553 | `log_loss` 6.677010239141553 |
| clip+renormalise LL | 6.677010239141553 | `clip_renormalize` 6.677010239141553 | – |
| Brier (unscaled) | 0.4702047619047618 | U 0.47020476190476196 (scaled/K 0.0313470); V2 same; M 0.4702047619047618 | – |
| accuracy | 0.666667 | U 0.666667 | – |
| macro-F1 (15 classes) | 0.211111 | U, V2, M 0.211111 | `labels=15`: 0.211111; default labels: 0.633333 |
| weighted-F1 | – | U 0.638889 | 0.638889 |
| balanced accuracy | – | V2 0.7, M 0.7 | 0.7 |
| per-class AP | {0:1, 1:0.166667, 2:1, 3:1, 5:1} | U identical | Shot AP 1.0 |
| macro AP (nanmean) | 0.833333 | U 0.833333 | – |
| top-label ECE | – | V2 (10, [a,b)) 0.205; Exp 8 (15, (a,b]) 0.371667; unified floor 0.371667 (row 2 lands in bin 8 vs 9, but is alone in its bin here) | – |
| bootstrap replicate with all multiplicities 1 | – | strict inf, macro-F1 0.211111 (= point estimate) | – |
| replicate without the zero match / with it | – | 0.784486 / inf | – |
| `percentile_interval([0..9, +inf])` | – | (0.25, inf) | – |
| Bayes rule ≡ argmax (m+f)·p | – | True for uniform, moderate and f = 0.7; moderate changes row 4 to Shot | – |

Brier differences between implementations are at the 1e-16 level (rounding order only).
