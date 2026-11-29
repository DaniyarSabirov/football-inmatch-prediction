# Experiment 7: Random Forest with a five-event history (RF-H5)

**Task.** `actions15_360current_v1`. **Status.** Complete, 2026-11-26. **Integrity verdict:
PASS WITH LIMITATIONS** (§9).

| | |
|---|---|
| Rows / matches | 690,147 out-of-fold rows from 304 Tier B matches; 83 final-test matches never loaded |
| Input | \(H_t = (e_{t-4},\dots,e_t)\), 79-column position-specific one-hot, identical to XGB-H5 / MLR-H5 / MLP-H5 / LSTM-H5 |
| Model | `sklearn.ensemble.RandomForestClassifier` 1.9.0, Gini, bootstrap \(m = N_\text{train}\), \(B = 200\), probability averaging |
| Search | 8 prespecified candidates (A–H), nested match-grouped CV (5 outer × 4 inner), canonical unclipped inner log loss |
| Fits | 175 = 160 inner + 15 outer refits (3 prespecified seeds per fold); 35,000 trees |
| Run | `exp7-20261126T163217-cc5a43da`, one uninterrupted pass, 16:32:17–18:45:52 |
| Methodology | `docs/thesis/10_random_forest_h5.md` |

## 1. Headline (canonical convention)

The canonical evaluator does not clip probabilities. In outer fold 2 the primary forest assigns
probability **exactly 0** to the observed class of **2** of 690,147 rows (seed 1: 1 row;
seed 2: 1 row). The canonical pooled log loss of RF-H5 is therefore **+∞** for every seed, and
every canonical log-loss difference to a comparator is +∞. This is the prespecified,
researcher-approved treatment (decision of 2026-11-26, fixed before the run). The other four
folds are finite.

| Model | Log loss (canonical) | Brier | Accuracy | Macro-F1 | Weighted-F1 | Shot AP | Shot precision | Shot recall | Correct Shot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic F0 | 1.15850 | 0.52249 | 0.6505 | 0.1004 | 0.5497 | 0.0336 | 0 | 0 | 0 |
| Markov 2 | 1.06807 | 0.49375 | 0.6659 | 0.1204 | 0.5731 | 0.0527 | 0 | 0 | 0 |
| XGB-H2 | 1.06761 | 0.49365 | 0.6659 | 0.1208 | 0.5731 | 0.0529 | 0 | 0 | 0 |
| XGB-H5 | 1.05185 | 0.48798 | 0.6668 | 0.1325 | 0.5778 | 0.0769 | 0.400 | 0.0017 | 12 |
| MLR-H5 | 1.10297 | 0.50569 | 0.6491 | 0.1219 | 0.5579 | 0.0585 | 0.167 | 0.0001 | 1 |
| MLP-H5 | 1.05267 | 0.48838 | 0.6668 | 0.1302 | 0.5762 | 0.0757 | 0.255 | 0.0018 | 13 |
| LSTM-H5 | 1.05147 | 0.48803 | 0.6669 | 0.1298 | 0.5767 | 0.0808 | 0.373 | 0.0039 | 28 |
| **RF-H5** | **+∞** | 0.49062 | 0.6659 | 0.1081 | 0.5644 | 0.0753 | undefined (0 Shot predictions; stored as 0) | 0 | 0 |

The comparators' metrics are recomputed from their stored predictions. They equal experiment
6C's tables to 1e-12. Shot support is 7,212.

**Shot metrics.** Shot AP ranks all rows by \(\hat p_\text{Shot}\) and does not depend on argmax
decisions. Shot precision and recall are argmax quantities. RF-H5 makes no argmax Shot prediction, so its Shot
precision is 0/0, i.e. **undefined**. The stored 0 follows the established `zero_division = 0` convention of the
evaluator (`evaluation_v2.py`); it is not a measured precision.

## 2. Prespecified clipped sensitivity (SECONDARY, descriptive only)

The convention is \(-\log\mathrm{clip}(\hat p_y, \varepsilon, 1-\varepsilon)\), with \(\varepsilon\) the float64 machine
epsilon (the scikit-learn 1.9 `log_loss` convention). It is applied to all models. It changes no
comparator's per-row loss and was never used for any choice.

| Reference | RF-H5 − ref | rel. | 95 % CI (match bootstrap) | Folds RF-H5 better |
|---|---:|---:|---|---:|
| **XGB-H5** | +0.02004 | +1.91 % | [+0.01935, +0.02080] | 0 / 5 |
| **LSTM-H5** | +0.02042 | +1.94 % | [+0.01964, +0.02128] | 0 / 5 |
| **MLP-H5** | +0.01922 | +1.83 % | [+0.01842, +0.02006] | 0 / 5 |
| **MLR-H5** | −0.03108 | −2.82 % | [−0.03244, −0.02972] | 5 / 5 |
| XGB-H2 | +0.00428 | +0.40 % | [+0.00346, +0.00512] | 1 / 5 |
| Markov 2 | +0.00382 | +0.36 % | [+0.00299, +0.00466] | 2 / 5 |
| Logistic F0 | −0.08662 | −7.48 % | [−0.08909, −0.08428] | 5 / 5 |

- **RF-H5 clipped log loss.** 1.07189 for the primary seed; seed 1: 1.07203; seed 2: 1.07103.
- **Zero rows.** The two zero-probability rows contribute 0.000104 to the clipped log loss.
- **Excluding the zero rows.** Without them, the mean loss would be 1.07179. This is **not a
  metric**: the zero rows may not be dropped. It shows that the ranking does not depend on
  them.
- **The zero rows do not explain the finite deficit.** They cause the infinite strict loss, but
  without them RF-H5 would still be +0.0199 worse than XGB-H5 (1.07179 vs 1.05185). The deficit is
  spread over all current-event classes (§6).

**Strict (canonical) CIs.** The canonical tables (`paired_differences.csv`) store NaN. The evaluator
multiplies match multiplicities by per-match loss sums, and 0 · ∞ = NaN for replicates that do not draw
an affected match.

**Recomputation** (`final_audit/bootstrap_strict_masked_and_clipped.csv`). The strict bootstrap was recomputed
over the sampled matches only (positive multiplicity):
- **Replicates.** 851 of 1,000 are +∞ (exactly those drawing match 3869220 or 3893825) and 149 are finite.
- **Quantiles.** The 2.5 % quantile (numpy 'linear', order statistics 25–26) is finite. The 97.5 % quantile
  (order statistics 975–976, both +∞) is +∞.
- **Strict 95 % interval.** It has **no finite upper bound**:

| Reference | Strict Δ | Strict 95 % interval |
|---|---:|---|
| XGB-H5 | +∞ | [+0.01969, +∞) |
| LSTM-H5 | +∞ | [+0.02001, +∞) |
| MLP-H5 | +∞ | [+0.01883, +∞) |
| MLR-H5 | +∞ | [−0.03174, +∞) |
| XGB-H2 | +∞ | [+0.00387, +∞) |
| Markov 2 | +∞ | [+0.00339, +∞) |
| Logistic F0 | +∞ | [−0.08772, +∞) |

No finite strict interval exists, and none is reported.

## 3. Selected configurations

| Fold | Selected | Pooled inner LL | Outer LL (primary) | Train rows (bootstrap pool) | Validation rows |
|---|---|---:|---:|---:|---:|
| 0 | D (depth 16, leaf 5, sqrt) | 1.07816 | 1.07938 | 552,724 | 137,423 |
| 1 | C (depth ∞, leaf 20, sqrt) | 1.07096 | 1.06419 | 552,322 | 137,825 |
| 2 | C | 1.06979 | **+∞** (2 zero rows) | 551,095 | 139,052 |
| 3 | C | 1.07013 | 1.06909 | 552,457 | 137,690 |
| 4 | D | 1.07956 | 1.07653 | 551,990 | 138,157 |

**Inner selection under the strict rule** (`inner_cv_scores.csv`):
- **E, F, G, H.** They had at least one inner true-class zero in **every** fold (E 1–2 rows,
  F 28–35, G 159–172, H 619–687) and could never be selected.
- **C.** It had one zero row in folds 0 and 4, where D was selected instead.

**Clipped inner scores** (recorded as diagnostics, never used): F would have ranked first in
every fold (≈ 1.055), then E (≈ 1.063). The strict rule therefore excluded the configurations
that rank highest on inner data under the clipped convention. Their outer-validation performance
is **unknown**: it was never computed, and computing it would be a new, unauthorised variant.

## 4. Zero probabilities (`zero_probability_diagnostics.csv`, `supplementary_analysis/true_class_zero_rows.csv`)

| | Primary | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Exact zero entries (of 10.35 M) | 2,414 | 2,128 | 2,304 |
| Rows with true-class p = 0 | 2 (Shot, Dribble) | 1 (Shot) | 1 (Shot) |
| True-class p < 1e-4 | 6 | 5 | 6 |
| Smallest positive probability | 5.96e-8 | 1.17e-7 | 4.66e-8 |

The two zero rows are described below (`final_audit/zero_true_class_rows.csv`).

**Checked directly in the fold-2 outer-training rows (551,095).** Each complete history–target
combination occurs there **0 times**. The histories themselves do occur (456 and 32 rows), and so do the
target classes (Shot 5,798 rows, Dribble 6,527 rows). These are unseen *combinations*, not unseen
histories or classes. In all 200 trees, the leaf reached by each row has target fraction exactly 0.
Event ids: `f00fcca2-902f-4b1e-af2f-927bb66bc887` (period 4, sequence position 0) and
`cf91ce98-84f9-4a67-9aec-6c57888d6953` (period 1, position 935).

| Fold | Match | History ⟨e_{t−4}, …, e_t⟩ | Observed | Rows with this history | XGB-H5 p(observed) |
|---|---:|---|---|---:|---:|
| 2 | 3869220 | ⟨START, START, START, START, Pass⟩, seq_pos 0 | Shot | 568 | 1.2e-4 |
| 2 | 3893825 | ⟨Duel, Clearance, Pass, Pass, Pass⟩ | Dribble | 38 | 1.0e-5 |

The comparators assign small positive probabilities through a softmax or additive smoothing.
The forest's leaf frequencies are exactly 0.

## 5. Secondary metrics (paired match bootstrap, RF-H5 − reference)

| Reference | Brier | Accuracy | Macro-F1 | Weighted-F1 | Shot AP |
|---|---|---|---|---|---|
| XGB-H5 | +0.00264 [+0.00245, +0.00284] | −0.00094 [−0.00130, −0.00060] | −0.0244 | −0.0134 | −0.0016 [−0.0035, +0.0004] |
| LSTM-H5 | +0.00260 | −0.00099 | −0.0217 | −0.0122 | −0.0055 [−0.0082, −0.0028] |
| MLP-H5 | +0.00224 | −0.00090 | −0.0221 | −0.0117 | −0.0003 [−0.0026, +0.0019] |
| MLR-H5 | −0.01506 | +0.01681 | −0.0138 | +0.0066 | +0.0168 |
| Markov 2 | −0.00312 [−0.00346, −0.00283] | −0.00002 [−0.00033, +0.00026] | −0.0123 | −0.0087 | +0.0226 |

**Argmax decisions** (`per_class_metrics.csv`):
- **Classes predicted.** RF-H5 predicts only 6 classes (Pass, Carry, Ball Recovery, Clearance,
  Pressure, Block).
- **Carry.** Carry is predicted 336,541 times against a support of 227,728.
- **Shot.** No Shot is predicted. The expected Shot count \(\sum_i \hat p_\text{Shot}\) is
  7,210.3 (true 7,212).
- **Calibration.** Classwise ECE is 0.0038 and top-label ECE 0.0188.

**Brier vs log loss, relative to Markov 2 and XGB-H2.** RF-H5 has the better Brier score but the
worse clipped log loss. The two scores weight the probability mass on rare observed outcomes very
differently. This pattern is consistent with poorly estimated small probabilities. It does not by
itself prove that cause.

## 6. Decomposition by current class (clipped sensitivity; `supplementary_analysis/`)

Versus XGB-H5 (Δ = +0.02004), every current class contributes positively. The largest
contributions are:
- Pressure: 29.8 % of Δ (85,965 rows, mean +0.048);
- Carry: 21.5 % (mean +0.013);
- Duel: 7.1 % (mean +0.124);
- Shot: 5.9 % (mean +0.111);
- Pass: 5.3 % (mean +0.003).

Versus Markov 2, RF-H5 is better on Pass (−0.0096) and Carry (−0.0059) but worse on Pressure
(+0.024) and Shot (+0.116). Versus MLR-H5 most of the RF-H5 advantage comes from Pressure
(73 % of Δ; mean −0.183). The canonical decomposition is in `decomposition_by_current_class.csv`;
it is +∞ in the strata containing the zero rows.

## 7. Forest complexity and importance

| | D (folds 0, 4) | C (folds 1–3) |
|---|---:|---:|
| Tree depth (mean / max) | 16 / 16 | 36 / 48–56 |
| Nodes per tree (mean) | 1,561–1,592 | 1,569–1,581 |
| Leaves per forest (total) | ≈ 157,000–159,000 | ≈ 157,000–158,000 |
| Median leaf: distinct rows / bootstrap weight | 29 / 46 | 80 / 127 |
| Share of zero class fractions in leaves | 0.62 | 0.52 |
| Fit / predict (s, 4 / 1 threads) | 30 / 1.4 | 35–40 / 1.8 |
| Pickled size / checkpoint (compressed npz) | 58 MB / 27 MB | 58 MB / 30 MB |

- **Workload.** Total fit time 6,863 s (inner 6,349 s); runner wall time 8,013 s; peak RSS
  1.91 GB.
- **Distinct rows per tree.** A mean share of 0.6321 of the training rows, matching
  \(1-(1-1/N)^N\).
- **Node counts.** Node counts are not parameter counts in the sense of a neural network.

**Grouped impurity importance** (mean decrease in Gini, a training-set quantity; 15 forests):

| Position | Share |
|---|---:|
| e_t | 0.72–0.75 |
| e_{t−1} | 0.17–0.19 |
| e_{t−2} | 0.05 |
| e_{t−3} | 0.02 |
| e_{t−4} | 0.01 |

**Held-out permutation importance** of whole position blocks (seed 11, 10 repeats):
- **Clipped convention** (`supplementary_analysis/`): log-loss increase e_t 0.83–0.90,
  e_{t−1} 0.17–0.19, e_{t−2} 0.035–0.040, positions beyond the Markov-2 context 0.042–0.047.
- **Canonical convention.** Undefined in fold 2, and +∞ in one block of fold 1, because the
  permuted rows contain zeros.

Importance values are associations under this encoding (correlated positions, one-hot blocks), not
causal effects. The small values for e_{t−3} and e_{t−4} do **not** show that older positions are
unnecessary for football prediction in general: they describe this model and these features only.

## 8. Verification

| Audit | Result | Location |
|---|---|---|
| Runner integrity audit | 80 PASS, 4 INFO, 0 FAIL | `integrity_audit.csv` |
| Independent audit (own traversal, bootstrap re-draws of all 3,000 trees, node reconstruction of 71,105 nodes, Gini, importances, metrics, bootstrap, raw JSON of 60 matches / 135,738 rows) | 67 / 67 PASS (attempt 3; see §10) | `independent_audit/` |
| Interruption / single-run audit | 15 / 15 PASS | `interruption_audit/` |
| Final adversarial audit (training-set absence of the zero combinations, leaf-level cause, strict masked bootstrap, all 160 inner fits, selection and freeze timing, lifecycle effects, 30 further raw-JSON matches / 68,830 rows) | 34 / 34 PASS | `final_audit/` |
| Historical results (baselines, 5, 5B, 6A, 6B, 6C, both audits) | unchanged | runner + audit §8 |
| Tests | 707 passed, 0 skipped (664 earlier + 43 new; final run after the experiment) | `tests/` |

## 9. Findings and limitations

| ID | Class | Finding | Effect on predictions / metrics | Action |
|---|---|---|---|---|
| F1 | MAJOR (scientific, prespecified) | Exact zero probabilities. The canonical log loss of RF-H5 is +∞ (2 rows in fold 2), and the strict rule excluded the candidates E–H on inner data | Defines the headline. Finite comparisons exist only under the descriptive sensitivity | Reported as prespecified. No smoothing or recalibration (it would be a new variant needing authorisation) |
| F2 | MINOR | `evaluation_v2` bootstrap with +∞ per-match sums: 0 · ∞ = NaN gives NaN canonical CIs | Canonical CIs undefined (NaN). No finite result is affected | Historical evaluator not modified. The correct [finite, +∞] intervals are reported by the audit |
| F3 | MINOR (audit code) | Audit attempts 1–2 failed on the verifier's own comparison predicates (NaN = NaN; last-ULP CSV round-trip; ±∞ percentile interpolation) and on lifecycle files edited after the run | None. No data, model or metric changed | Predicates corrected and regression-tested; audit stage re-run alone. Failed attempts preserved in `data/interim/random_forest_h5_experiment7/audit_attempt{1,2}_failed/`. One requirement was narrowed: "all 12 executed sources identical" became "all 10 computational sources identical" plus a hash report for the 2 lifecycle files edited after the run (verifier, supervisor) |
| F4 | INFORMATIONAL | B = 200 is not fully converged on inner data: 200 → 400 trees changes the inner LL by −1.0e-4 (C) and −5.1e-4 (E). More trees also reduce zero rows | Unknown, small | Kept as prespecified (`execution_evidence/benchmark_pre_freeze.json`) |
| F5 | INFORMATIONAL | The 17 MB `independent_audit/raw_reconstruction_60_matches.csv` (135,738 rows) | None | Kept locally, not in Git (see `independent_audit/RAW_RECONSTRUCTION_NOT_IN_GIT.md`); its SHA-256 is in `checksums_supplementary.json` |

**Other limitations.**
- **Input.** Five-event, type-only history.
- **Search.** A compact 8-candidate search.
- **Seed variation.** Seed variation of the clipped log loss is about 0.001.
- **Training rows vs the neural models.** MLP-H5 and LSTM-H5 trained on about 90 % of the
  outer-training rows, while RF-H5 grew its trees from all of them. The effect of that
  difference is unknown.
- **What the CIs cover.** They resample matches of fixed predictions; they do not cover refit,
  selection or seed uncertainty. The pairwise comparisons are descriptive (no multiplicity
  correction).
- **Reproducibility scope.** Bit-identity was verified on this machine only.

## 10. Execution record, interruption and recovery

**Session interruption.** The assistant session preparing the experiment was interrupted on
2026-11-26 (usage limit) after the first pre-freeze benchmark and **before** the full experiment
was launched.
- **Benchmark attempt 1** had crashed at its final dense-vs-sparse step: `len()` of a scipy
  sparse matrix in `canonical_proba`, corrected to `shape[0]`. No `benchmark.json` was written.
- **On resumption**, no experiment process, checkpoint or result existed. The benchmark was
  repeated. Its model outputs (34 fit and convergence lines) are identical to attempt 1's; only
  wall time and RSS differ.

**Launch.** The protocol was then frozen (`protocol_freeze.json`, 16:32:08), tested (703 passed),
smoke-tested through the supervisor, and launched at 16:32:17.

**The run.** The full run executed in **one uninterrupted pass**:
- one experiment attempt (exit 0);
- **all 175 fits computed, 0 loaded from checkpoints**;
- 175 checkpoints, each written once, in strictly increasing time order, between 16:32:56 and
  18:37:05;
- no temporary files;
- the frozen hashes equal the executed hashes (`interruption_audit/`).

**Fresh refits.** Fresh refits reproduce the stored predictions bit-identically:
- fold 0 primary (runner);
- fold 1 primary and one inner fit (audit);
- fold 2 primary, including its two zero rows (interruption audit).

**caffeinate.** `caffeinate -d -i -w <supervisor>` held PreventUserIdleDisplaySleep and
PreventUserIdleSystemSleep for the whole run and for each audit re-run. No assertion remained
afterwards.

**Processes.**

| Process | Supervisor | Experiment | Audit | caffeinate |
|---|---:|---:|---:|---:|
| Main run | 60101 | 60105 | 62785 (attempt 1, exit 1) | 60103 |
| Audit re-run (attempt 3) | 63102 | — | 63110 | 63103 |

There are no worker processes: one forest's trees are built by threads inside the experiment
process.

## 11. Reproduction

```bash
.venv/bin/python scripts/run_random_forest_h5_experiment7.py --benchmark     # fold-0 inner data only
.venv/bin/python scripts/supervise_random_forest_h5_experiment7.py --detach  # experiment + independent audit (refuses if complete)
.venv/bin/python scripts/supervise_random_forest_h5_experiment7.py --detach --audit-only
.venv/bin/python scripts/audit_interruption_experiment7.py
.venv/bin/python scripts/analyze_random_forest_h5_experiment7.py
.venv/bin/python -m pytest tests/test_random_forest_h5_experiment7.py
```

**Hashes and versions.**
- Configuration SHA-256: `3b3695559e42e6fc1e75df29946c89c2dc7a8e1d16f89024dd04dcab1461f0f8`.
- Model source digest: `03f61b8f1b65c6e3af663bdf41a9c91991e83c59988aaeffe5e260c3f0ec92d2`.
- Seeds: base 20261123, folds 20261027, bootstrap 7, permutation 11.
- Environment: Python 3.11.1, NumPy 2.4.6, pandas 3.0.5, SciPy 1.17.1, scikit-learn 1.9.0,
  Apple M1 (4P + 4E), 8 GB.
- Large artefacts (git-ignored): `data/interim/random_forest_h5_experiment7/`, 592 MB, holding
  the predictions and 175 checkpoints.
