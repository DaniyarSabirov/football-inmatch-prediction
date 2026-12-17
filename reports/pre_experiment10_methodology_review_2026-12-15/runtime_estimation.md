# Runtime estimation for Experiment 10 (evidence-based, nothing run)

**Script and outputs.** Script: `scripts/runtime_estimation.py`. Output: `audit_outputs/runtime_estimates.json`.

**Source data.** `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/training_time.csv`:
- per **fold task** wall-clock seconds;
- columns `variant, configuration, fold, seconds, pid, source`;
- `source = exp8` rows are the Experiment 8 MLR/XGB runs that Experiment 9 reused.

## 1. Verification of ChatGPT's quoted figures

| Quoted | Source value | Statistic | Median | Verdict |
|---|---|---|---|---|
| MLR 540.29 s | `training_time_summary.csv` MLR/exp9 mean_seconds_per_fold = 540.29 | **mean over 85 fold tasks** (17 configs × 5) | 177.6 s | value verified; mean inflated by one 26,906 s task (H1+S-GEO+S-VIS fold 3; the other 4 folds took 504–587 s) |
| XGB 366.68 s | XGB/exp9 mean = 366.68 | mean, 85 tasks | 329.1 s | verified |
| MLP 145.46 s | MLP/exp9 mean = 145.46 | mean, 155 tasks | 127.4 s | verified |
| LSTM 549.60 s | LSTM/exp9 mean = 549.60 | mean, 120 tasks | 529.3 s | verified |
| RF 252.54 s | RF-mix/exp9 mean = 252.54 (RF-orig 252.47) | mean, 155 tasks | 146.8 s | verified; RF-orig and RF-mix share fits, so their times must not be summed |
| SMARKOV ≈ 13 s | SMARKOV/exp9 mean = 12.95 | mean, 60 tasks | 7.6 s | verified |

**What one number measures.** One number is the wall-clock time of one *fold task*: data slicing, any inner tuning, the final fit and prediction of the outer validation fold.

| Family | Inner tuning inside the task | Seeds and candidates |
|---|---|---|
| XGB | yes: 4 inner boosters for the number of rounds, plus the refit | — |
| MLR | no: `C = 10` fixed, one L-BFGS fit plus Newton polish | — |
| MLP / LSTM | no: fixed candidate F | one seed |

The times were measured while 2–3 jobs ran **in parallel**, so they include contention. Feature preparation is *not* included: Exp 8/9 features were cached.

**The averaged configurations are mostly not the ones Exp 10 needs.** The Exp 9 means average over 17–31 configurations, mostly single-group spatial sets. For the configurations Experiment 10 needs, the medians differ a lot:

| Family | H1 | H2 | H5 | H1+S-GEO | H2+S-GEO | H5+S-GEO |
|---|---|---|---|---|---|---|
| MLR (exp8) | 217 | 104 | 764 | 1,926 | 605 | **3,174** |
| XGB (exp8) | 360 | 823 | 485 | 431 | 847 | 654 |
| MLP (exp9) | 38 | 63 | 95 | 131 | 180 | 154 |
| LSTM (exp9) | 239 | 513 | 665 | 622 | 436 | 687 |

Values are median seconds per fold task. They are not monotone in input size (e.g. MLR H1 > H2; XGB H2 > H5), because L-BFGS iterations, early-stopping rounds and contention vary. That is why a range is given below, not a point estimate.

## 2. The formula

**ChatGPT's example.** `R = Σ_m n_config · n_fold · n_cand · n_seed · r̄_m`, with
6 · 5 · (540.29 + 366.68 + 145.46) = 6 · 5 · 1,052.43 = **31,572.9 s = 8.770 h**. The arithmetic is verified.

**Problems.**
1. **Double counting.** `n_cand` must be 1 for families whose fold task already includes the inner tuning (XGB). Multiplying by candidates counts that tuning twice.
2. **Wrong unit costs.** The means are dominated by configurations other than the ones needed, and one MLR outlier inflates the MLR mean.
3. **Missing family.** LSTM, the second-costliest family, is left out of the example.
4. **No overheads.** Contention, feature building, evaluation and bootstrap are ignored.

**Proposed formula.**

`R = Σ_{(m, c)} n_fold · n_seed · r_med(m, base(c)) · f`

where:
- `base(H_w+T)` = H_w and `base(H_w+S+T)` = H_w+S-GEO;
- `f ∈ {1.0, 1.2, 1.5}` (best / expected / conservative) covers the extra 3–10 columns and run-to-run variance.

The value of `f` is an **assumption**: no +T configuration has been run.

## 3. Estimates (sequential compute hours; wall-clock lower with parallel jobs)

| Plan | Fold tasks | Best (f = 1.0) | Expected (1.2) | Conservative (1.5) |
|---|---|---|---|---|
| Pilot (XGB H5+T, XGB H5+S+T, MLR H5+T; plus XGB H5+S-GEO fold-0 reproduction) | 16 | 2.8 h | 3.4 h | 4.2 h |
| Main core (4 families × 6 +T configs) | 120 | 19.7 h | 23.7 h | 29.6 h |
| + XGB group ablation (T-CLOCK only, T-GAP only on H5+S) | 10 | 1.8 h | 2.2 h | 2.7 h |
| + Design C probe (XGB H1+T^(5), H2+T^(5)) | 10 | 1.6 h | 2.0 h | 2.5 h |
| + neural seed replicates (MLP, LSTM × H5+T, H5+S+T × 2 seeds) | 40 | 4.5 h | 5.3 h | 6.7 h |
| **Main total (includes the pilot tasks)** | 180 | **27.6 h** | **33.2 h** | **41.5 h** |
| Extended (main + RF-mix 6 configs + Design C for MLR/MLP/LSTM + T-only + MLP/LSTM tuning sensitivity) | ≈ 300 | ≈ 40 h | ≈ 50 h | ≈ 65 h (rough; not computed per cell) |

**Wall-clock.** The machine is an 8 GB M1, and at most 2–3 concurrent Python jobs avoid swapping (project experience, Exp 6–9).
- Expected main wall-clock: about **14–20 h** with 2 parallel workers. Conservative: about **24–30 h**.
- MLR on H5+S+T dominates: about 4.4 h for 5 folds alone at the base median.
- Feature preparation: under 1 minute. The full audit (raw-table load, joins, all gap and count computations) ran in 4.1 s. With feature-card tests: under 10 min.
- Evaluation and bootstrap: in Exp 9 evaluation ran outside the training timers. *Inference*: 1,000 match-bootstrap replicates × ~50 comparisons take minutes, not hours.

## 4. Memory and disk

- **Memory.** A dense design matrix of 690,147 × ~130 float64 columns (H5 one-hot 79 + S-GEO with indicators + T) is about 0.7 GB. That matches the scale of the Exp 8/9 jobs that ran within 8 GB at 2–3 jobs in parallel. No new peak-RSS measurement was made; this is *inference*.
- **Disk: a binding constraint.**
  - Free space on the data volume is **18 GiB of 228 GiB** (92% used; `df -h`, 15 Dec).
  - Exp 9 checkpoints use 31 GB (`data/interim/unified_spatial_experiment9/checkpoints`), about 2.6 GB per variant for 155 fold tasks, i.e. **≈ 17 MB per fold task** (out-of-fold probability arrays plus state).
  - The main plan (180 tasks) needs ≈ 3 GB. That is feasible, but the extended plan and model weights (LSTM/XGB states) must be budgeted.
  - **Decision needed:** store only out-of-fold probabilities as float64 `.npz` per fold, and no model states except the reproduction checks.

## 5. Safe execution strategy

1. **One model family per process.** libomp aborted (SIGSEGV) when torch, xgboost and sklearn shared a process in earlier experiments; this is project memory and the Exp 9 docstring rule "run ONLY in torch worker processes, never with xgboost".
2. **At most 2 concurrent workers.** Pin `OMP_NUM_THREADS` per worker (e.g. 4 + 4).
3. **Long runs.** Run as detached supervisor processes under `caffeinate -di`. Use resumable per-fold checkpoints and atomic writes (the existing Exp 9 resume pattern).
4. **Order of work.** Run the pilot first and gate the main run on its reproduction check:
   - same rows;
   - baseline 𝓛 within 1e-4 of the stored value, or bit-identical for deterministic families.
5. **Disk guard.** Check free disk space before each fold task (abort below 5 GB).
