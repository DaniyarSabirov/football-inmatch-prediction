# Independent reconstruction: count / generative model families

Audit date: 2026-12-28. Task: `actions15_360current_v1`, K = 15 classes. Class ids are 0-based in code
(c = id + 1 in the notation standard). In this document the formulas use the **code ids k ∈ {0,…,14}**.
<START> = id 15.

**How this was done.** The mathematics below was reconstructed only from the source code and the YAML
configurations. No `docs/*.md`, thesis, `results/**/*.md` or `reports/**` file was read. Three kinds of
non-source artefact were read: the stored checkpoint `meta.json` / `proba.npy` files under `data/interim/`,
the selection CSVs under `results/unified_benchmark_audit_2026-12-07/tables/selection/`, and the canonical
evaluation manifest. They were used only to check that the code was actually run as reconstructed. No
final-test data and no raw data were read. No repository file was modified. The scratch scripts are
`checks.py` and `meta.py` (temporary directory outside the repository; not published).

Status labels used: **verified** (checked from the code and, where marked, numerically), **inferred**
(follows from the code but was not executed), **unresolved**.

---

## 0. Common infrastructure (all families)

### Rows
- `src/unified_benchmark/data.py:79` `HistoryRows.from_table(tb, n_previous=4)` keeps only the
  `row_eligible` rows (`src/sequence_models/event_history.py:124-129`). These are rows whose current event
  has a usable 360 snapshot and a valid target. On Tier B there are 690,147 such rows
  (`src/spatial_experiment8/data.py:25,54`).
- Every count family is fitted only on these eligible rows of the training matches. Fold 0 has 552,724
  training rows (`tables/selection/*.csv`, column `train_rows`). Rows that are not eligible enter only as
  **history positions** of the window.
- **Exception:** the HMM. See §7.

### Window
- `history_ids` (`event_history.py:54-79`) returns the columns (e_{t-4}, …, e_t), oldest first.
- A lag position before the start of the (match, period) sequence holds PAD = 15.
- The lags are previous **canonical observations** of the same sequence, whatever their 360 status.
- `Inputs.ids(feature)` (`data.py:47-49`) takes the last w columns, so H_w = (e_{t-w+1}, …, e_t).
- e_t can never be PAD (`encode`, line 86).

### Outer folds
- The 5 match-grouped folds are read from the `scenarioD15` key of the folds file (`data.py:71`). This is
  only the name of experiment 2's fold assignment.
- `verify_folds` (`splits.py:110-121`) enforces that train = complement of validation and that every
  match is validated exactly once.

### Nested inner CV (identical rule in both code bases)
- `fast_models.nested_cv` (`src/unified_benchmark/fast_models.py:193-250`) and experiment 9's
  `inner_splits` + `select_by_inner_cv` (`scripts/unified_spatial_experiment9/run_worker.py:90-119`)
  implement the same procedure.
- For outer fold v there are 4 inner splits. Each split trains on 3 of the other folds and holds out the
  4th.
- The selection criterion is the **pooled strict inner log loss**: Σ −log p(y) over all held-out inner
  rows, divided by their total count.
- Ties go to the earlier grid value (key `(round(score, 12), grid.index)`).
- The model is then refitted on all outer-training rows and predicts the outer fold once.
- Leakage guards: `fast_models.py:220-221` and `run_worker.py:97-98`.
- **Verified** (code).

### Class weighting
- None in any family covered here. No `sample_weight`, no re-weighted prior, no balanced loss.
- Every prior is the empirical training frequency (smoothed for FREQ). **Verified** (code).

---

## 1. FREQ: empirical frequency

`Frequency` (`fast_models.py:58-68`); built by `make` (`:176-178`); α from config
`frequency.alpha = 1.0` (`configs/unified_benchmark_audit_v1.yaml:23`).

$$p(y=k)=\frac{N_k+\alpha}{N+K\alpha},\qquad \alpha=1\ \text{(fixed; grid [None], not tuned, fast_models.py:189)}$$

1. **Input:** none. The `ids` argument is ignored (`predict_proba` tiles the vector).
2. **Formula:** as above (Laplace smoothing).
3. **Estimation:** counts of y over the outer-training eligible rows.
4. **Hyperparameters:** none tuned.
5. **Class weighting:** none.
6. **Zeros:** p_k ≥ 1/(N+15) > 0. No zeros are possible.
7. **Numerical stability:** not applicable.
8. **Objective:** the posterior mean under a symmetric Dirichlet(1) prior. Equivalently, the MAP estimate
   under Dirichlet(2), or Laplace-smoothed multinomial MLE.
11. **Configurations:** only `none`. Experiment 9 `compatibility` (`src/unified_spatial_experiment9/registry.py:186-189`):
   *"unconditional frequency uses no inputs by definition (a spatial version would not be unconditional)"*.

---

## 2. MARKOV: back-off chain on H1 / H2 / H5 (unified benchmark)

`MarkovBackoff` (`fast_models.py:71-115`). Grid `markov.alpha_grid = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]`,
`min_context_count = 20` (not tuned) (`unified_benchmark_audit_v1.yaml:24-26`). Driver:
`scripts/unified_benchmark/run_fast_models.py:29-63`.

### Input
- The window H_w. The context of length j is the suffix c_j = (e_{t-j+1}, …, e_t), j = 1, …, w.
- The suffix is keyed by `_codes`, a base-16 polynomial (`fast_models.py:51-55`).
- With `start_symbol=True` (the primary setting), PAD is an ordinary context symbol.
- With `start_symbol=False` (job `MARKOVHIST|H2`, `run_fast_models.py:29`), any context of length ≥ 2
  that contains PAD is removed from both the counts and the lookup (`:87`, `:110-111`). This is the
  historical markov2 rule.

### Formula (hard back-off, not interpolation)
For j ≥ 2, let C(c_j) = Σ_k C(c_j, k) over the training rows. Then

$$p(y=k\mid H_w)=\begin{cases}\dfrac{C(c_{j^*},k)+\alpha}{C(c_{j^*})+K\alpha}, & j^*=\max\{j\in\{2..w\}: C(c_j)\ge n_{\min}\}\ \text{exists}\\[2mm]
\dfrac{C(e_t,k)+\alpha}{C(e_t)+K\alpha}, & \text{else, if } C(e_t)>0\\[2mm]
\dfrac{N_k+\alpha}{N+K\alpha}, & \text{else (current class unseen)}\end{cases}$$

- Lines 79-83: the first-order table and its frequency fallback. Lines 85-94: the levels j = 2..w, each
  keeping only the contexts with `tot >= min_count`. Lines 97-115: lookup from the longest level down.
- The same α is used at every level.
- The first-order level has **no** n_min threshold. It only needs C(e_t) > 0.
- An unseen context therefore falls back to the next shorter context, then to e_t, then to the frequency
  table.

### Remaining items
3. **Estimation:** closed-form counts over the training eligible rows.
4. **Hyperparameters:** α by nested inner CV. The selected α (verified from the selection CSVs) was 0.3
   for H1, 0.1 for H2 and 0.1 for H5 in all 5 folds, never at a grid edge. MARKOVHIST H2 chose 0.1 in 4
   folds and 0.3 in 1.
5. **Class weighting:** none.
6. **Zeros:** none possible. p ≥ α/(C+Kα) ≥ 0.01/(5.6·10⁵) ≈ 1.8·10⁻⁸ > 0.
7. **Numerical stability:** plain ratios of counts; log-space is not needed.
8. **Objective:** each table is the Dirichlet(α) posterior mean, equivalently the MAP estimate under
   Dirichlet(α+1), of its multinomial. The back-off composite is **not** the maximiser of any single
   likelihood. Log loss enters only through the choice of α.
10. **Order:** a chain of maximum order w (back-off chain). Context levels used, from the fold-0 CSV:
    - H5: level 5 for 91.1 % of rows, level 4 for 5.6 %, level 3 for 2.5 %, level 2 for 0.7 %, level 1
      for 0.06 %.
    - H2: level 2 for 99.94 % of rows.
11. **Configurations:** H1, H2, H5, plus MARKOVHIST|H2. The experiment 9 registry refuses every spatial
    and temporal cell:
    - `registry.py:200-203`: *"count model over discrete states; continuous s_t has no exact discrete
      equivalent (adapted model: SMARKOV with S-DISC)"*.
    - S-DISC cells are refused at `:192-194` because `discrete_spatial=False`.
    - Temporal cells are refused at `:190-191`.
    - No code path runs MARKOV with continuous S-GEO or with T features.

**Numerical check (verified):** a toy H2 example was compared with hand counts. The result agrees for
(PAD,e_t) with ≥ 20 rows (own table), for a rare context (back-off to e_t), for e_{t-1}e_t, and for an
unseen e_t (frequency). `start_symbol=False` backs the PAD context off to e_t, as intended. The historical
`canonical_baselines.markov2_predict` (`src/sequence_models/canonical_baselines.py:103-108`) is the same
rule as MARKOVHIST|H2 (inferred from the code).

---

## 3. NB: categorical naive Bayes on H_w (unified benchmark)

`CategoricalNB` (`fast_models.py:118-145`). Grid `naive_bayes.alpha_grid = [0.01 … 10]`
(`unified_benchmark_audit_v1.yaml:27-29`).

$$\log P(y=k\mid x)=\log\pi_k+\sum_{j=1}^{w}\log\theta_{j,x_j,k}-\log Z,\quad
\pi_k=\frac{N_k}{N},\quad \theta_{j,v,k}=\frac{N_{jvk}+\alpha}{N_k+\alpha V_j}$$

- V_j = 15 for e_t and 16 for each lag (lag categories include PAD) (`:131`).
- The prior is **unsmoothed**. The code raises an error if a class is absent (`:126-127`).
- The posterior is normalised with a max-shift (log-sum-exp; `:143-145`), computed on unique cells.

Remaining items:
- **Numerical check (verified):** identical to `sklearn.naive_bayes.CategoricalNB(alpha=0.3,
  min_categories=[16,16,15])` up to a maximum absolute difference of 5·10⁻¹⁶.
- **Estimation:** closed-form counts.
- **Objective:** maximises the **joint** generative likelihood p(x, y) under conditional independence,
  with Lidstone smoothing on the likelihoods. It does **not** minimise conditional cross-entropy. Log
  loss only selects α.
- **Selected α:** 0.3 (H1, H2); 0.3 or 1.0 (H5).
- **Zeros:** none in practice. Each θ ≥ α/(N_k+αV) > 0, and with w ≤ 5 factors the class log-gaps are far
  below the 745-nat underflow limit.
- **Configurations:** H1, H2, H5 only. Continuous spatial cells are refused
  (`registry.py:165-167` notes; the rule is at `:200-203`).

---

## 4. HNB-hist / HNB-gauss / HNB-hist-T / HNB-gauss-T: hybrid naive Bayes (experiment 9)

`HybridNB` (`src/unified_spatial_experiment9/models_count.py:127-196`), `SpatialDiscretiser` (`:76-124`),
fold driver `fold_hnb` (`run_worker.py:135-167`), temperature `fit_temperature` (`run_worker.py:123-132`).
Config `families.HNB` (`configs/unified_spatial_benchmark_experiment9_v1.yaml:71-84`):
- α grid [0.1, 0.3, 1, 3];
- `n_bins` 10;
- `count_cap` 6;
- variance floor 1e-3 (constructor default `var_floor=1e-3`, `models_count.py:129`; not read from the
  config, but the value matches it).

**"-T" means TEMPERATURE scaling, not temporal features. Verified:**
- `registry.py:172-176`: *"HNB-hist with temperature scaling p ~ exp(z / T); T fitted on the inner-CV
  out-of-fold predictions"*;
- config lines 79-84 (an amendment after the fold-0 smoke run);
- code `run_worker.py:157-166`.

No temporal feature enters any HNB model. Experiment 10 has no HNB family
(`scripts/temporal_experiment10/run_worker.py:245`).

### Joint log score
$$z_k(x,s)=\log\pi_k+\sum_{j=1}^{w}\log\theta^{H}_{j,x_j,k}+\sum_{f\in F}\ell_f(s_f\mid k),\qquad
p(y=k\mid x,s)=\frac{e^{z_k}}{\sum_m e^{z_m}}$$

- π_k = N_k/N is counted once. The history part reuses `CategoricalNB.log_theta` without its prior
  (`:169-177`).
- Normalisation is a max-shift softmax (`logsumexp_normalise`, `:69-72`).

### Spatial factor ℓ_f, by registered type (`feature_type`, `:56-66`)

| Type | Levels / density | ℓ_f(s_f \| k) |
|---|---|---|
| categorical (`actor_pitch_third` 3, `actor_pitch_zone` 9) | registered levels + 1 missing level | log[(N_{f,l,k}+α)/(N_k+αL)] |
| binary | {0, 1, missing} (L = 3) | same Lidstone |
| count | {0, …, cap−1, ≥cap, missing}, cap = 6 (L = 8) | same Lidstone |
| continuous, **hist** | B = 10 equal-frequency bins. Cut points are `np.quantile` of the observed values of the **fit partition** (`:96-100`), duplicates are merged by `np.unique`, and the outer bins are open. Plus 1 missing level (L ≤ 11). | same Lidstone on the bin index. The bin widths are common to all classes and cancel. |
| continuous, **gauss** | per-class μ_{f,k} and σ²_{f,k} (ddof = 0) on observed values. σ² = max(σ², 10⁻³·pooled var). A class with ≤ 1 observation uses the pooled var, and an empty class uses the pooled mean (`:149-157`). | log(1−p^miss_{f,k}) − ½[log 2πσ² + (s−μ)²/σ²] if observed; log p^miss_{f,k} if missing. p^miss = (M_{f,k}+α)/(N_k+2α) (`:158-160`, `:183-190`). |

- In the gauss variant only the continuous columns are Gaussian. Categorical, count and binary columns
  stay Lidstone.
- The discretiser is refitted inside every `HybridNB.fit`, so every inner fit uses its own inner-training
  cut points (no leakage; verified from the code).

### Number of factors
w history factors + |F| spatial factors. Verified with the experiment 8 registry:

| Group | Columns | Continuous | Count | Categorical | Binary |
|---|---|---|---|---|---|
| S-ACTOR | 9 | 7 | 0 | 2 | 0 |
| S-LOCAL | 10 | 4 | 6 | 0 | 0 |
| S-DIRECTIONAL | 7 | 2 | 5 | 0 | 0 |
| S-SHAPE | 14 | 14 | 0 | 0 | 0 |
| S-VIS | 10 | 4 | 3 | 0 | 3 |
| **S-GEO** | **40** | 27 | 11 | 2 | 0 |

So H5+S-GEO multiplies 1 + 5 + 40 = 46 terms (prior, history, spatial), and H5+S-GEO+S-VIS multiplies 56.

### Temperature (-T variants)
- The inner-fold z matrices of the **selected α** are concatenated (`run_worker.py:150-156`).
- T* = argmin over T ∈ [10⁻², 10³] of the mean of −log softmax(z/T)_y. Bounded 1-D search in log T,
  computed in log-space (`fit_temperature`, `:123-132`).
- The outer prediction is p^T = softmax(z/T*), with **z including log π**, i.e. p ∝ π^{1/T} Π lik^{1/T}.
- α is chosen first, on the untempered loss, and T second. They are not selected jointly.
- The inner models are fitted on 3/5 of the data while the outer model uses 4/5 (standard, small
  mismatch).

### Estimation and objective
- Closed-form counts and moments, i.e. joint generative MLE with Lidstone/Beta smoothing.
- T is the **only** parameter fitted by conditional cross-entropy minimisation, on training-only inner
  out-of-fold scores. α is selected by inner log loss.
- No class weighting.

### Why many correlated features make HNB over-confident (formula)
- For two classes k and m, the log-odds is
  z_k − z_m = log π_k/π_m + Σ_j log θ ratios + Σ_f [ℓ_f(s_f|k) − ℓ_f(s_f|m)].
- If d features are (near-)copies of one quantity, the same log-likelihood ratio is added d times. The
  posterior becomes ∝ π_k · p(s|k)^d. This is the correct posterior raised to an exponent d on the
  likelihood, i.e. an effective temperature of 1/d on the evidence.
- Under conditional dependence the log-odds magnitude therefore grows roughly linearly with the number of
  redundant features, and the posterior collapses onto one class.
- S-GEO contains **exact deterministic duplicates**. Verified in `src/spatial_experiment8/extraction.py:100-105`
  and `registry.py:51-64`:
  - `actor_distance_to_goal_line = 105 − actor_x`;
  - `actor_distance_to_touchline = min(y, 68−y) = 34 − |y−34| = 34 − actor_distance_to_longitudinal_centerline`;
  - `actor_pitch_third` and `actor_pitch_zone` are functions of (x, y);
  - `actor_distance_to_goal` and `goal_opening_angle` are also functions of (x, y);
  - `opponents_within_5m ≤ 10m ≤ 15m` are nested counts.
- Missingness is shared as well. When the snapshot orientation is unresolved, many player-based columns
  are missing together. Each of them contributes the same "missing" evidence (a missing level in hist, a
  Bernoulli factor in gauss), so this evidence is counted many times.
- The Gaussian variant adds a second mechanism. With σ² floored at 10⁻³·pooled var, a value 1 pooled sd
  from a low-variance class mean costs about ½·10³ = 500 nats, so log-gaps above 745 nats are reachable
  and `exp` underflows to an exact 0.

**Toy check (verified, synthetic):** one informative N(0.5·y, 1) feature, duplicated d times, 2 dominant
classes, α = 1.

| d | hist mean LL (nats) | gauss mean LL (nats) |
|---|---|---|
| 1 | 0.683 | 0.682 |
| 5 | 0.976 | 1.102 |
| 20 | 3.74 | 4.91 |
| 40 | 10.46 | 10.74 |

**Stored-run evidence** (checkpoint `meta.json`, verified):
- For HNB-hist, inner pooled log loss on H5+S-GEO is ≈ 4.14 nats.
- T* is about 5 for every S-GEO cell:
  - HNB-hist|H5+S-GEO: T = 5.06–5.10;
  - HNB-hist|S-GEO: T = 5.88–5.92;
  - HNB-gauss-T|S-GEO+S-VIS: T = 7.58–7.73.
- History-only cells have T ≈ 1: HNB-hist-T|H1 T = 1.000; H5 T ≈ 1.25.
- A T of about 5 is *consistent with* an effective over-counting of the evidence by a factor of about 5.
  This is an inference; no isolating experiment was run.

### Exact zeros (from `proba.npy`, all 5 folds pooled)
- HNB-hist and HNB-hist-T: **0** exact zeros in every cell.
- HNB-gauss:
  - S-VIS-containing cells (H_w+S-VIS, S-VIS, H_w+S-GEO+S-VIS, S-GEO+S-VIS): 1,961–2,389 exact zeros
    each, and **6–8 true-class zeros**, so the strict log loss is +∞;
  - S-GEO, S-ACTOR and S-LOCAL cells: 12–99 exact zeros (no true-class zeros).
- HNB-gauss-T: S-VIS cells still have 898–1,331 zeros and **2 true-class zeros** (strict LL +∞). S-GEO+S-VIS
  cells have 129–194 zeros.
- The temperature is applied in probability space after `logsumexp_normalise(z / T)`. T ≈ 1.2–1.5 does
  not remove gaps larger than 745·T nats.

### Configurations
- All 31 continuous cells (verified by the checkpoint directories):
  - history-only H1, H2, H5;
  - 7 spatial-only cells;
  - 15 H_w × single group;
  - 6 H_w × {S-GEO, S-GEO+S-VIS}.
- No S-DISC cells (`discrete_spatial=False`, rule `registry.py:192-194`).
- In history-only cells HNB-gauss is a copy of HNB-hist (`run_worker.py:143-147`). Such a cell is a
  categorical NB with α grid [0.1 … 3], a narrower grid than the unified NB.

---

## 5. SMARKOV: spatially conditioned back-off chain (experiment 9)

`SpatialMarkov` (`models_count.py:220-262`); states `discrete_state` (`:200-213`), `DISCRETE_LEVELS`
(`:216`); driver `fold_smarkov` (`run_worker.py:170-185`). Config `families.SMARKOV`: α grid
[0.01 … 10] (same as MARKOV), n_min = 20 (`exp9 yaml:85-88`).

### States q(s_t), all fixed and registered (nothing learned)

| State | Definition | Levels |
|---|---|---|
| S-DISC-ZONE | `actor_pitch_zone` ∈ {0..8} (3 thirds × 3 channels). Raises an error if NaN, so it is never missing on eligible rows. | 9 |
| S-DISC-PRESS | min(`opponents_within_5m`, 2) ∈ {0, 1, 2}; NaN → 3 | 4 |
| S-DISC-ZP | 4·zone + press | 36 |

### Key and formula
- The key is code(c_j)·L + q (unique because q < L; `:237`).
- For w ≥ 1 the levels are j = w, …, 1, all combined with q. The q-only level (j = 0) exists only when
  w = 0 (`:234-236`).

$$p(y=k\mid H_w,q)=\frac{C(c_{j^*},q,k)+\alpha}{C(c_{j^*},q)+K\alpha},\ \ j^*=\max\{j\in 1..w: C(c_j,q)\ge n_{\min}\}$$

- If no j qualifies, the model uses the **history-only** `MarkovBackoff(α, n_min, start_symbol=True)`
  fitted on the same rows (`:232`, `:249`), which then backs off to e_t and to the frequency table.
- The full order is therefore (c_w, q) → … → (e_t, q) → c_w → … → c_2 → e_t → freq. It is a hard
  back-off, and a short context *with* q is preferred over a long context without q.
- With w = 0: p(k|q) if C(q) ≥ 20, else the frequency table with the same α.

### State-space size
- The number of possible keys at level j is 15·16^{j−1}·L.
- H5+S-DISC-ZP: up to 15·16⁴·36 ≈ 3.5·10⁷ possible keys at j = 5. Only contexts with ≥ 20 rows are
  stored.
- Fold-0 level shares for H5+S-DISC-ZP:
  - (c_5, q): 68.9 % of rows;
  - (c_4, q): 14.1 %;
  - (c_3, q): 10.4 %;
  - (c_2, q): 5.2 %;
  - (e_t, q): 1.3 %;
  - history-only fallback: 0.1 %.

### Remaining items
- **Numerical checks (verified):** with a constant q the model equals `MarkovBackoff` exactly (max |Δ| = 0).
  A toy (e_{t−1}, e_t, q) cell matches hand counts (level code 102).
- **Estimation:** counts over training eligible rows.
- **Selected α:** 0.1 for H2 and H5, 0.3 for H1, 0.01–1.0 for q-only. Not at a grid edge except
  S-DISC-PRESS in fold 1 (α = 0.01).
- **Zeros:** none possible (α > 0). No exact zeros were found.
- **Objective:** Dirichlet posterior means per table, as for MARKOV.
- **Configurations:** {ZONE, PRESS, ZP} × w ∈ {0, 1, 2, 5}, 12 cells (verified checkpoints).
  - History-only cells are refused (`registry.py:211-212`: *"SMARKOV without q(s_t) is the original
    Markov chain (cell = MARKOV)"*).
  - Continuous cells are refused (`:200-203`).

---

## 6. T-MARKOV: temporal-state chain (experiment 10, exploratory)

`run_tmarkov` and `tmarkov_state` (`scripts/temporal_experiment10/run_worker.py:147-189`). It reuses the
experiment 9 `SpatialMarkov`, `select_by_inner_cv` and `inner_splits` unchanged, with the experiment 9
SMARKOV α grid and n_min = 20.

### State q_t, from the frozen temporal table (`src/temporal_experiment10/features.py`)
- **H1:** q = `t_in_stoppage` = 1[τ_t > ν_p], with nominal ν = 2700 s (periods 1–2) and 900 s
  (periods 3–4) (`features.py:104-106`). 2 levels.
- **H2, H5:** q = bin(Δτ_{t,1}), where Δτ_{t,1} = τ_t − τ_{t−1} between canonical observations
  (`features.py:108-117`; the indexing g[i:] = τ[1:n−i+1] − τ[0:n−i] was checked for i = 1, 2).
  Levels:
  - 0: Δτ = 0;
  - 1: (0, 1] s;
  - 2: (1, 3] s;
  - 3: (3, 10] s;
  - 4: > 10 s (`searchsorted(side='left')` on [1, 3, 10]);
  - 5: undefined gap (START at lag 1).

  **6 levels.**

### Formula, chain and objective
- The formula, back-off and objective are identical to SMARKOV (§5) with this q.
- The chain is (c_w, q) → … → (e_t, q) → history-only back-off → freq, maximum order w.
- Fold-0 level shares:
  - H5+T: (c_5, q) 87.1 %;
  - H2+T: (c_2, q) 99.8 %;
  - H1+T: (e_t, q) 100 %.
- Selected α: 0.3 (H1), 0.1 (H2: 4 of 5 folds), 0.1 (H5).
- Cells run: H1+T, H2+T, H5+T (verified checkpoint directories).

### Notes
- **Implementation inconsistency (minor):** the registered config says the H2 and H5 state has
  *"5 levels"* (`temporal_features_experiment10_v1.yaml:66-69`), but the code uses 6, adding an
  "undefined" level. The worker docstring (`run_worker.py:9-10`) documents this. The 6th level occurs
  exactly when e_{t−1} = START, which the window already encodes, so it adds no information and is
  harmless.
- **Label inconsistency:** "T-MARKOV|H_w+T" uses **one** discretised temporal variable. The notation rule
  says "+T means aligned T_w", which is 6 + 2(w−1) columns. For H1 no gap enters at all.
- **Unguarded path:** `run_fold` for T-MARKOV (`:193-196`) ignores `cell.spatial` and `cell.temporal_cols`.
  A call with e.g. `H5+S+T` would silently run the same temporal-state chain under a spatial label. The
  stored results contain no such cell.

---

## 7. HMM: windowed categorical HMM (experiment 9, exploratory_adapted)

The model class is `CategoricalHMM` (`src/sequence_models/categorical_hmm.py`); the driver is `fold_hmm`
and `hmm_sequences` (`run_worker.py:188-223`), and prediction is `hmm_window_predict`
(`models_count.py:273-309`).

Settings (exp9 yaml:89-98): 8 states, pseudo-count 1.0, init_self_transition 0.0, seed [0] (single
seed), max_iter 200, tol 1e-6. **Nothing is tuned.**

### Model
- Hidden state q_t ∈ {1..8}, start distribution π, transition matrix A, event emission B^E (8×15).
- Optional zone emission B^Z (8×9, S-DISC-ZONE). The emission is factorised: B^E·B^Z, with event and zone
  conditionally independent given the state (`_log_emission`, `:156-166`).
- A missing zone (−1) is marginalised exactly: the factor is 1.

### Training (EM / Baum–Welch, `fit` `:212-252`)
- **E-step:** scaled forward–backward in probability space with a per-(sequence, t) emission offset. The
  log-likelihood is Σ log c_t + offsets (`_forward` `:168-186`, `_backward` `:188-194`).
- γ = αβ, normalised. ξ = Σ_t α_t(i) A_ij b_{t+1}(j) β_{t+1}(j)/c_{t+1}, with padded transitions masked
  out.
- **M-step:** expected counts + pseudo-count 1 on the start, transition and emission rows, then
  normalisation (`:239-243`, `:260-268`).
- The objective is log p(o_{1:T}) + 1·Σ log θ (`_log_prior` `:196-204`). This is the **MAP estimate under
  a Dirichlet(2) prior** on every row. EM maximises the penalised *marginal joint likelihood of the event
  sequences*, not the next-event cross-entropy.
- Stopping rule: |Δobjective|/n_obs < tol, or max_iter.

**Training rows:** `hmm_sequences` uses **all canonical events of the outer-training matches**, one
sequence per (match, period). This includes events without a usable 360 snapshot (rows that are not
eligible).
- Verified for fold 0: n_observations = 626,421, against 552,724 eligible training rows, in 516 sequences.
- Zones are taken from the feature table for eligible events and set to −1 (marginalised) otherwise.
- Only outer-training matches are used, so there is no leakage of validation rows.

**Convergence:** fold 0 H5 stopped at n_iter = 200 with `converged: False` (EM was monotone). The model is
a single-seed local optimum.

### Prediction (`hmm_window_predict`)
- Only the window H_w is used: forward filtering over the observed positions of the window.
- The initial distribution is `startprob` if the window's first observed event is the sequence's first
  event, otherwise the stationary distribution of A (`stationary`, `:266-270`).
- The zone emission multiplies only the **current** event's likelihood. Zones of lagged events are not
  used.

$$p(y=v\mid H_w[,g_t])=\sum_j\Big(\sum_i\hat\alpha_t(i)A_{ij}\Big)B^E_{jv},\qquad \hat\alpha_t=p(q_t\mid \text{window})$$

- Each step is normalised (`new /= new.sum`). Probability space; no logsumexp is needed because there are
  at most 5 steps.
- All parameters are > 0 because of the pseudo-count, so no zeros were found and none are expected.

**Numerical checks (verified):** on a toy model,
- a window that starts at the sequence start equals the full-sequence filter (max |Δ| = 2.8·10⁻¹⁷);
- the filter equals brute-force path enumeration at t = 2 (max |Δ| = 5.6·10⁻¹⁷);
- EM was monotone.

**Approximation:** starting from the stationary distribution is an approximation. The exact marginal at
the window start would be π·A^{t−w+1}. The windowing discards everything before the window by design.

**Configurations:** H1, H2, H5, and H1/H2/H5+S-DISC-ZONE (6 cells, verified). The fitted HMM is the same
for every w; only the prediction window differs. Refusal rules:
- `registry.py:195-196`: *"the HMM zone emission is registered for S-DISC-ZONE only"*;
- `:213-214`: *"continuous Gaussian HMM emissions failed historically (experiment 1); only S-DISC-ZONE"*
  (in practice already caught by `:200-203`);
- spatial-only cells are refused through `needs_history` (`:206-208`).

---

## 8. Historical modules (not used by the benchmark families)

Not imported by the unified benchmark, experiment 9 or experiment 10 count families (verified by grep):
- `src/sequence_models/backoff_markov.py`: an *interpolated* hierarchical-Dirichlet back-off,
  p_ℓ = (C + β p_{ℓ−1})/(N + β);
- `markov.py`;
- `hmm.py`: categorical × Gaussian emissions;
- `zones.py`: thirds from the event x.

`canonical_baselines.py` holds the 2026-11-19 baselines (frequency, markov1, markov2). The unified MARKOV
reproduces markov2 through MARKOVHIST|H2. These modules are listed only to show that the benchmark's
MARKOV is a *hard* back-off, not the interpolated one.

---

## 9. Findings

### Correct and verified
1. Every count family fits only on training-fold eligible (360-current) rows. The exception is the HMM
   (see U1). There is no validation-row leakage in the counts, the cut points or the selection. The guards
   are at `fast_models.py:220`, `run_worker.py:97` and `:436`. Inner fits refit the discretiser and the
   count tables.
2. The MARKOV hard back-off matches hand counts. NB equals sklearn CategoricalNB. SMARKOV with a constant q
   equals MARKOV. HNB with no spatial columns equals NB. The windowed HMM equals the filter and brute
   force.
3. No class weighting anywhere. FREQ, MARKOV, SMARKOV, T-MARKOV and NB cannot produce exact zeros (α > 0).
4. The config grids match the code (`grid()` `fast_models.py:188-190`; `select_by_inner_cv` reads
   `alpha_grid` from the yaml). The one exception is the HNB variance floor (hard-coded default 1e-3,
   numerically equal to the config).
5. "-T" in HNB-*-T is temperature scaling, not temporal features.

### Implementation inconsistencies
- **I1. Degenerate α selection for HNB-gauss.** In HNB-gauss cells containing S-VIS (S-VIS, H_w+S-VIS,
  S-GEO+S-VIS, H_w+S-GEO+S-VIS), the inner pooled strict log loss is +∞ for **every** α. Verified: fold 0
  `inner_pooled_log_loss` = {0.1: inf, 0.3: inf, 1: inf, 3: inf}. The tie rule then returns the first grid
  value, 0.1, so α was not actually selected.
- **I2. Mixed numerical spaces in HNB.** α is selected on probability-space strict loss, which is
  infinite after underflow. T is fitted in log-space, which stays finite. The final p^T is formed in
  probability space again, so true-class zeros remain: HNB-gauss-T has 2 such rows in each of the 4 S-VIS
  cells.
- **I3. Selected α at grid edges for HNB.** HNB-hist chose the **upper** edge α = 3.0 in most spatial
  cells (all S-ACTOR, S-LOCAL, S-SHAPE and S-GEO cells, all folds). HNB-gauss often chose the lower edge
  0.1. The registered grid [0.1, 3] is narrower than the MARKOV/NB grid [0.01, 10], so the optimum may lie
  outside it.
- **I4. T-MARKOV state levels.** The config says 5 levels and the code uses 6. The 6th is redundant with
  START in H_w. Minor and documented in the worker docstring.
- **I5. T-MARKOV "+T" label.** The label does not mean the aligned T_w block (a single variable; nothing
  for gaps at H1). Also, `run_fold` would accept S cells and silently ignore S. Not exercised.
- **I6. Terminology in code docstrings.** `registry.py:143` and `fast_models.py:9` say
  "order-(w−1) back-off Markov chain". The notation standard requires "maximum order w". This is a
  documentation-only inconsistency in historical code; it was not edited.

### Mathematical / modelling issues (not coding bugs)
- **M1. HNB conditional independence is grossly violated.** S-GEO contains exact affine duplicates
  (goal-line = 105 − x; touchline = 34 − centreline distance) and deterministic functions (third, zone,
  distance to goal, angle from (x, y)). It also contains nested counts and shared missingness. The
  product of 40–50 such factors over-counts the evidence. This is consistent with:
  - uncalibrated HNB inner losses of about 4.1–4.6 nats;
  - fitted T ≈ 5–7.7;
  - underflow zeros in the Gaussian variant.

  Calling this a cause would require an ablation, for example de-duplicated features.
- **M2. Gaussian misspecification of bounded or point-mass features.** With the variance floor
  1e-3·pooled var, the log-density is unbounded below, which produces log-gaps above 745 nats and exact
  zeros. Inferred as the mechanism of the S-VIS zeros (fractions and counts of visible area); the cause
  was not isolated.

### Unresolved / protocol questions
- **U1. HMM training population.** HMM EM uses all canonical events of the training matches, including
  events without a 360 snapshot (626,421 observations against 552,724 eligible rows in fold 0). The
  canonical rule is "no extra training rows for non-spatial models". Whether this exploratory adaptation
  was explicitly approved could not be determined without the documents. Evaluation rows are unaffected.
- **U2. HMM convergence and seeds.** The HMM hit max_iter = 200 without converging in fold 0 H5, with a
  single seed and no tuning of the number of states. Its results are those of an unconverged local
  optimum.
- **U3. HNB temperature fitting data.** T is fitted on inner models trained on 3/5 of the data and
  applied to an outer model trained on 4/5. Over-confidence grows with training size only weakly, but the
  transfer of T was not verified.
