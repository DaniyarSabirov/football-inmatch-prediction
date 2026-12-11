# Random Forest zero-probability audit

**Summary.** The infinite strict log loss of Random Forest H5 (experiment 7) is real. It is not
an evaluation bug. Two out-of-fold rows receive probability **exactly 0** for the event that
actually happened. The unsmoothed RF stays in every table as the primary RF result, with strict log
loss **+∞**. Smoothed variants are reported separately as different, explicitly labelled models.

**Correction (2026-12-08).** An earlier version of this document said that zeros are *not* the reason
RF ranks below the boosted and neural models. That statement was wrong and is withdrawn. Smoothing
the *already selected* forest leaves RF H5 about 0.020 nats behind XGBoost H5 (§4). The deficit
comes from the **selection rule**. Pooled *strict* inner log loss gives +∞ to every candidate with
even one inner zero, and these are exactly the deep, high-resolution forests. If a tiny mixture
λ = 10⁻⁶, fixed a priori, is applied to every candidate *before* inner selection, the inner CV
selects candidate F in all folds. Its outer log loss is **1.052679**: +0.00083 vs XGBoost H5
(95 % CI 0.00056 to 0.00110), and statistically indistinguishable from MLP H5 (+0.000009, CI −0.00039
to 0.00038). Details are in §7.

## 1. Mechanism (`mathematical_verification.md` V6)

`p_k(x) = (1/T) Σ_t c_{t,ℓ_t(x),k} / n_{t,ℓ_t(x)}`. A probability is 0 iff class `k` is absent from
the leaf that `x` reaches in **all** 200 trees. The selected candidates are C
(`min_samples_leaf = 20`, unlimited depth) and D (`max_depth = 16`, `min_samples_leaf = 5`), both
with `max_features = sqrt` (`hyperparameters.csv`). Rare contexts therefore end in small leaves,
and rare classes are missing from them. Probabilities are averages of leaf frequencies, so RF does
not minimise log loss during training (Gini splits) and nothing prevents zeros. RF frequency
estimates are known to be poorly calibrated for probability use (Provost & Domingos 2003;
Boström 2007; Niculescu-Mizil & Caruana 2005).

## 2. Where the zeros are (`tables/zero_probability_investigation.csv`, `tables/zero_probability_rows.csv`)

| Prediction | Zero entries (of 10,352,205) | Rows with any zero | Rows with true class = 0 |
|---|---:|---:|---:|
| RF H5 primary (seed replicate 0) | 2,414 | 1,466 | **2** |
| RF H5 seed replicate 1 | 2,128 | 1,270 | 1 |
| RF H5 seed replicate 2 | 2,304 | 1,654 | 1 |
| XGB / MLP / LSTM / MLR / Markov / NB H5 | 0 | 0 | 0 |

Zero entries by class (primary): 50/50 898, Dispossessed 478, Dribble 462, Goal Keeper 458,
Shot 112, Interception 4, Duel 2. These are the rare classes.

The two rows with true-class probability 0 (both in outer fold 2):

| Match | Period, position | Window `e_{t−4} … e_t` | True next | RF argmax (p) |
|---|---|---|---|---|
| 3869220 | 4, seq_pos 0 | `<START>, <START>, <START>, <START>, Pass` | **Shot** | Carry (0.929) |
| 3893825 | 1, seq_pos 935 | `Duel, Clearance, Pass, Pass, Pass` | **Dribble** | Carry (0.476) |

The first row is the first event of an extra-time period: a kick-off pass followed directly by a
shot. That context (`<START>×4, Pass`) occurs once per period, and in training it is never
followed by a Shot. All three seed replicates assign that row `p(Shot) = 0`. The strict log loss
is +∞ for every seed, so the result does not depend on the seed.

**Comparison with softmax models.** The smallest true-class probability of any H5 softmax model
is 5.96e-8 (MLP), 3.76e-6 (LSTM) and 7.34e-6 (XGB). These models never output exact zeros.

## 3. Clipping is not a fix (`tables/clipping_sensitivity.csv`, `figures/fig4_rf_clipping_sensitivity.pdf`)

| ε | clip only (sklearn convention) | clip + renormalise |
|---:|---:|---:|
| 1e-15 | 1.071885 | 1.071885 |
| 1e-12 | 1.071865 | 1.071865 |
| 1e-9 | 1.071845 | 1.071845 |
| 1e-6 | 1.071825 | 1.071825 |
| 1e-4 | 1.071810 | 1.071846 |
| float64 eps (2.2e-16) | 1.071889 (reported historically as "clipped") | — |

Only two rows are affected, so the clipped value moves by just 8e-5 across ε. It still depends on
an arbitrary constant, and the unclipped `p = 0` is the model's actual statement. The clipped
values are descriptive only.

## 4. Remedies as separate model variants (inner-CV tuned, never on the outer fold)

Implementation `scripts/unified_benchmark/rf_remedies.py` (tests:
`tests/test_unified_benchmark_rf_remedies.py`, 4 passed). For every outer fold the forest selected
by experiment 7 is kept. For leaf smoothing, the inner forests are re-grown from the recorded
seeds and verified to be **identical** to experiment 7's stored inner fits (20/20 inner forests, H5).
The smoothing parameter is chosen by pooled **strict** inner log loss.

| Variant | Definition | Selected | Strict LL | Zero rows | Brier | Acc. | Macro-F1 | Shot AP |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RF H5 unsmoothed (primary) | leaf-frequency average | — | **+∞** | 2 | 0.490624 | 0.66589 | 0.1081 | 0.0753 |
| R2 uniform mixture | `(1−λ)p + λ/K` | λ = 1e-6 (all folds, grid edge) | 1.071833 | 0 | 0.490624 | 0.66589 | 0.1081 | 0.0753 |
| R3 prior mixture | `(1−λ)p + λπ` | λ = 1e-6 (all folds, grid edge) | 1.071838 | 0 | 0.490624 | 0.66589 | 0.1081 | 0.0753 |
| R4 leaf Dirichlet (prior-centred) | per leaf `(c + aπ)/(n + a)` | a = 0.01 (all folds, grid edge) | 1.071832 | 0 | 0.490625 | 0.66589 | 0.1081 | 0.0753 |
| R5 leaf Laplace (untuned) | per leaf `(c + 1)/(n + K)` | fixed a = K | 1.080179 | 0 | 0.491682 | 0.66587 | 0.1075 | 0.0737 |
| reference: XGBoost H5 | | | 1.051849 | 0 | 0.487981 | 0.66683 | 0.1325 | 0.0769 |

### Why every tuned remedy runs to the lower edge of its grid

The forest in each outer fold was selected because its pooled strict inner log loss was the
smallest. A candidate with any inner zero would have inner log loss +∞ and could not be selected.
So **the selected forest has no inner zeros at all** (`inner_rows_true_class_zero_unsmoothed = 0`
in every fold, `tables/rf_mixture_grid_extension.csv`). On data without zeros, any smoothing only
moves probability mass away from correct, confident predictions. The inner criterion therefore
always prefers the least smoothing on the grid. When the grid was extended down to λ = 1e-12, the
inner optimum moved to the new edge (1e-12) in all 5 folds. This is a structural property of
"select by strict inner log loss, then tune smoothing by inner log loss", not a defect of the grid.

Consequences:

1. Inner-CV-tuned mixtures and Dirichlet smoothing converge to "the smallest positive amount of
   smoothing". They remove the +∞ but almost never change the other metrics.
2. The amount of smoothing that protects against *unseen* zero events cannot be learned from
   inner folds that contain none. It has to be fixed a priori, for example with Laplace's add-one
   rule (R5) or a λ chosen by a rule stated in advance, or it has to come from a model that is
   smooth by construction (softmax models).
3. Descriptive only (outer fold 2, not used for any choice): the outer log loss is fairly flat for
   λ from 1e-8 to 1e-4 (1.07006 to 1.06997). The practical choice of λ is therefore uncritical
   once λ > 0.

### Which remedy to report

For any statement about RF, report the unsmoothed RF with strict +∞ plus the count of
zero-probability rows. Smoothing only the forest that was already selected (R2–R5) removes the +∞
but leaves RF H5 about **+0.020 nats** behind XGBoost H5 (CI excludes 0). The reason is that the
forest itself was chosen under a rule that excludes every deep forest. If a finite RF number is
needed, the most informative one is therefore the **re-selected mixture variant of §7**
(`RF H5 reselect_mix1e-6`, 1.052679). It must be labelled as a different model and as a
diagnostic added after the fact (§7, caveats).

## 5. Remedies not applied, and why

- **Calibration (Platt / isotonic / temperature)** would need held-out calibration data inside
  each outer-training set. It is a different model class (RF + calibrator), and the assignment
  forbids calibrating on outer folds. It is not needed to resolve the +∞ question. Listed as future
  work.
- **Larger minimum leaf size**: candidate H (`min_samples_leaf = 50`) was already in the
  experiment-7 grid and was not selected. Larger leaves reduce zeros but also resolution.

## 6. RF H1 and RF H2 (new combinations)

Both use the experiment-7 protocol unchanged: 8 candidates, pooled strict inner log loss, seed
replicate 0 primary, and replicates 1 and 2 for seed robustness.

| Configuration | Selected (folds 0–4) | Strict LL | Zero rows | Seeds 1 / 2 | vs XGB same window (95 % CI) |
|---|---|---:|---:|---|---|
| RF H1 | A, A, A, A, A | 1.180469 | 0 | 1.181653 / 1.182686 | +0.02197 (0.02153, 0.02237) |
| RF H2 | D, D, D, D, D | 1.075486 | 0 | 1.075589 / 1.075949 | +0.00788 (0.00761, 0.00816) |

No true-class zero occurs on the outer folds of H1 and H2. Seed replicate 2 of RF H2 has 337 zero
entries, none on the true class. The selection is still distorted. On **H1, every candidate except
A (depth 8) has +∞ inner log loss in every outer fold** (`tables/rf_reselection.csv`,
`inner_strict_inf_*`). With only 15 contexts, a deep forest reproduces the empirical transition
matrix, in which 38 of 225 cells are zero (fold 0). The depth-8 forest with `max_features = sqrt` cannot
isolate all contexts, so it is the only finite candidate, but it is a poor model of the transition
matrix (+0.022 vs Markov H1). On H2, candidates C, E, F, G and H are +∞ in most or all folds.
The remedies R2–R5 applied to these selected forests change the log loss by less than 0.001
(`model_comparison` remedy rows in `tables/all_configurations_metrics.csv`).

## 7. Re-selection under an a-priori mixture (diagnostic variant `reselect_mix1e-6`)

**Procedure** (`scripts/unified_benchmark/rf_reselect.py`):

1. Set λ = 10⁻⁶, the smallest value of the R2 grid, fixed and not tuned.
2. For every outer fold k, compute the pooled inner log loss of `(1−λ)p + λ/K` for **all 8
   candidates**, using the stored inner true-class probabilities (inner folds only).
3. Select the minimum. Refit it on the four outer-training folds with the experiment-7 seed
   convention `derive_seed(base, k, 0, ci, 0)`.
4. Score the mixed probabilities once on outer fold k.

The outer fold is not used for any choice.

**Selections** (`tables/rf_reselection.csv`):

| Window | Primary (strict rule) | Re-selected | Inner +∞ candidates under the strict rule |
|---|---|---|---|
| H1 | A in all folds | E, D, B, E, E | B–H in all folds |
| H2 | D in all folds | F in all folds | E–H in all folds; C in 3 of 5 |
| H5 | D, C, C, C, D | F in all folds | E–H in all folds; C in 2 of 5 |

**Robustness to λ, inner data only** (`scripts/unified_benchmark/rf_reselect_lambda_sensitivity.py`,
`tables/rf_reselect_lambda_sensitivity.csv`): the re-selected candidates are identical for every
λ ∈ {10⁻¹², 10⁻⁹, 10⁻⁶, 10⁻⁴}. For H5 they stay F up to λ = 10⁻². The result therefore does not
depend on the particular small λ.

**Outer results** (`tables/all_configurations_metrics.csv`, `statistical_comparison.csv`):

| Variant | Strict LL | Zero rows | Brier | Acc. | Macro-F1 | Shot AP | Δ vs primary RF (95 % CI) | Δ vs reference (95 % CI) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| RF H1 reselect | 1.158641 | 0 | 0.522491 | 0.65047 | 0.1004 | 0.0336 | −0.02183 (−0.02226, −0.02137) | Markov H1: +0.000139 (0.000060, 0.000231) |
| RF H2 reselect | 1.068051 | 0 | 0.493661 | 0.66608 | 0.1149 | 0.0529 | −0.00743 (−0.00772, −0.00715) | Markov H2: +0.000212 (0.000090, 0.000337) |
| RF H5 reselect | 1.052679 | 0 | 0.487812 | 0.66710 | 0.1293 | 0.0771 | primary is +∞ | XGB H5: +0.00083 (0.00056, 0.00110); MLP H5: +0.000009 (−0.00039, 0.00038) |

**Interpretation.** Once the selection rule stops excluding deep forests, RF performs like the
other flexible models on every window. On H1 and H2 it is within 0.0002 nats of the Markov chain
of the same order. On H5 it is level with MLP H5 and 0.0008 behind XGBoost H5. The 0.020
deficit of the primary RF is an artefact of selecting by *strict* inner log loss for a model
family that can output exact zeros. It is not a property of random forests on this task.

**Caveats.**

- (i) This variant was designed after the primary RF results were known. It is a diagnostic, not a
  pre-registered model, and it must not replace the primary RF row.
- (ii) Only seed replicate 0 was refitted. The re-selected candidate is the same in all folds,
  and the primary RF seed spread is ≤ 0.0022 nats.
- (iii) The mixture keeps the strict log loss finite on these outer folds. It does not guarantee
  finite loss on new data beyond the floor `λ/K` (log loss ≤ ln(K/λ) ≈ 16.5 per row).
- (iv) A pre-registered alternative is to select by inner log loss *after* a fixed
  smoothing rule. This is recommended for any future RF experiment.
