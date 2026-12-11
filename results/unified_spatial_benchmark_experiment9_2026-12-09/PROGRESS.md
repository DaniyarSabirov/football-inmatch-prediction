# Progress - experiment 9 (unified spatial benchmark)

Last update: 2026-12-11T13:27:15+01:00. Generated from `progress.json` (do not edit by hand). Continuation: `CONTINUATION.md`.

Status counts: completed 1092, verified 6, reused 35

## completed (1092)

1092 tasks (listed in progress.json).

## verified (6)

| Task | Phase | PID | Started | Heartbeat | Finished | Note |
|---|---|---|---|---|---|---|
| performance|amendments | infra |  |  |  | 2026-12-10T14:11:40+01:00 | fold-claim locks, worker pools, 1-thread torch lanes (bitwise identical, equivalence_LSTM_H1_fold0.json), order-fixed RF sum (bitwise n_jobs-independent, equivalence_RF_njobs.json), supervisor; MPS re |
| evaluation|full_1000reps | G |  |  |  | 2026-12-10T14:11:40+01:00 | 335 cells, 413 comparisons, 0 pending/failed; rerun after status-summary fix reproduced model_comparison.csv and comparisons.csv byte-identically |
| audit|leakage | H |  |  |  | 2026-12-10T14:11:40+01:00 | history, features, population (1,825 checkpoints, all arms), neural, xgb: all pass |
| audit|audit1_reference_models | H |  |  |  | 2026-12-10T14:11:40+01:00 | 99/99 pass incl. new check K (HNB refit from definition) |
| audit|audit2_reference_metrics | H |  |  |  | 2026-12-10T14:11:40+01:00 | pass after audit amendments (ECE bin-edge convention, numerical ties); production unchanged |
| final|snapshot_and_manifest | K |  |  |  | 2026-12-10T14:19:39+01:00 | post snapshot = pre except new experiment-9 untracked paths; manifest 1,825 checkpoints; tests 816 passed |

## reused (35)

| Task | Phase | PID | Started | Heartbeat | Finished | Note |
|---|---|---|---|---|---|---|
| reuse|FREQ|none | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; history-only / no-input model; spatial features not involved |
| reuse|MARKOV|H1 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; history-only / no-input model; spatial features not involved |
| reuse|MARKOV|H2 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; history-only / no-input model; spatial features not involved |
| reuse|MARKOV|H5 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; history-only / no-input model; spatial features not involved |
| reuse|NB|H1 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; history-only / no-input model; spatial features not involved |
| reuse|NB|H2 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; history-only / no-input model; spatial features not involved |
| reuse|NB|H5 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; history-only / no-input model; spatial features not involved |
| reuse|XGB|H1 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; rounds 386,414,387,374,369; any at cap: False |
| reuse|XGB|H1+S-ACTOR | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 80,77,78,78,78; any at cap: False |
| reuse|XGB|H1+S-DIRECTIONAL | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; rounds 161,152,164,152,152; any at cap: False |
| reuse|XGB|H1+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 138,152,152,149,142; any at cap: False |
| reuse|XGB|H1+S-LOCAL | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 126,120,112,113,117; any at cap: False |
| reuse|XGB|H1+S-SHAPE | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 144,137,151,145,150; any at cap: False |
| reuse|XGB|H1+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 146,146,150,136,145; any at cap: False |
| reuse|XGB|H2 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 863,850,775,971,877; any at cap: False |
| reuse|XGB|H2+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 1.1e-16; rounds 156,157,157,156,153; any at cap: False |
| reuse|XGB|H5 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 259,268,250,241,239; any at cap: False |
| reuse|XGB|H5+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 168,167,163,167,162; any at cap: False |
| reuse|XGB|H5+S-GEO+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 173,173,173,172,169; any at cap: False |
| reuse|XGB|H5+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 213,218,222,222,221; any at cap: False |
| reuse|XGB|S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; rounds 163,163,160,156,163; any at cap: False |
| reuse|MLR|H1 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.7e-07); float64 phase ['lbfgs'] |
| reuse|MLR|H1+S-ACTOR | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; converged folds 5/5 (max /grad/ 4.6e-08); float64 phase ['newton'] |
| reuse|MLR|H1+S-DIRECTIONAL | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 1.8e-07); float64 phase ['newton'] |
| reuse|MLR|H1+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 1/5 (max /grad/ 1.9e-06); float64 phase ['lbfgs'] |
| reuse|MLR|H1+S-LOCAL | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 1.7e-07); float64 phase ['newton'] |
| reuse|MLR|H1+S-SHAPE | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 1.5e-08); float64 phase ['newton'] |
| reuse|MLR|H1+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.1e-07); float64 phase ['newton'] |
| reuse|MLR|H2 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.2e-07); float64 phase ['newton'] |
| reuse|MLR|H2+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.4e-07); float64 phase ['newton'] |
| reuse|MLR|H5 | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.5e-07); float64 phase ['lbfgs'] |
| reuse|MLR|H5+S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 0/5 (max /grad/ 6.1e-06); float64 phase ['lbfgs'] |
| reuse|MLR|H5+S-GEO+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 0.0e+00; converged folds 5/5 (max /grad/ 2.3e-07); float64 phase ['newton'] |
| reuse|MLR|H5+S-VIS | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; converged folds 5/5 (max /grad/ 9.6e-08); float64 phase ['newton'] |
| reuse|MLR|S-GEO | E |  |  |  | 2026-12-09T16:45:28+01:00 | verified; /dLL/ 2.2e-16; converged folds 5/5 (max /grad/ 2.4e-07); float64 phase ['newton'] |

## Event log (latest 80)

- 2026-12-10T09:55:51+01:00 - rf_lambda_inner_cv|RF|H5|fold3: completed 393s
- 2026-12-10T09:55:51+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold1: running started pid 43647
- 2026-12-10T09:56:28+01:00 - rf_lambda_inner_cv|RF|H5|fold4: completed 381s
- 2026-12-10T09:56:28+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold2: running started pid 43685
- 2026-12-10T10:02:28+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold1: completed 1262s
- 2026-12-10T10:02:28+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold3: running started pid 42951
- 2026-12-10T10:06:40+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold2: completed 1218s
- 2026-12-10T10:06:40+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold4: running started pid 43143
- 2026-12-10T10:12:30+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold0: completed 1994s
- 2026-12-10T10:12:48+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold0: running started pid 44135
- 2026-12-10T10:22:19+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold0: completed 1696s
- 2026-12-10T10:22:19+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold3: running started pid 43792
- 2026-12-10T10:23:55+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold1: completed 1683s
- 2026-12-10T10:23:55+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold4: running started pid 43647
- 2026-12-10T10:24:24+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold2: completed 1676s
- 2026-12-10T10:24:41+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold3: completed 1333s
- 2026-12-10T10:24:57+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold1: running started pid 44454
- 2026-12-10T10:26:02+01:00 - seed_sensitivity|LSTM__seed2|H5+S-GEO|fold4: completed 1162s
- 2026-12-10T10:26:17+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold2: running started pid 44504
- 2026-12-10T10:37:53+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold2: completed 696s
- 2026-12-10T10:37:53+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold3: running started pid 44504
- 2026-12-10T10:39:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold1: completed 861s
- 2026-12-10T10:39:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold4: running started pid 44454
- 2026-12-10T10:44:17+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold3: completed 1318s
- 2026-12-10T10:45:11+01:00 - rf_lambda_inner_cv|RF|H5+S-GEO|fold4: completed 1276s
- 2026-12-10T10:45:21+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold0: completed 1953s
- 2026-12-10T10:45:22+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold0: running started pid 44135
- 2026-12-10T10:48:53+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold4: completed 574s
- 2026-12-10T10:48:53+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold1: running started pid 44454
- 2026-12-10T10:50:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-ACTOR|fold3: completed 744s
- 2026-12-10T10:50:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold2: running started pid 44504
- 2026-12-10T10:53:27+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold0: completed 486s
- 2026-12-10T10:53:27+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold3: running started pid 44135
- 2026-12-10T10:55:57+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold1: completed 424s
- 2026-12-10T10:55:57+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold4: running started pid 44454
- 2026-12-10T10:57:38+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold2: completed 440s
- 2026-12-10T10:57:38+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold0: running started pid 44504
- 2026-12-10T11:02:12+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold3: completed 525s
- 2026-12-10T11:02:12+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold1: running started pid 44135
- 2026-12-10T11:03:28+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-LOCAL|fold4: completed 451s
- 2026-12-10T11:03:28+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold2: running started pid 44454
- 2026-12-10T11:04:59+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold0: completed 441s
- 2026-12-10T11:04:59+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold3: running started pid 44504
- 2026-12-10T11:08:45+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold1: completed 393s
- 2026-12-10T11:08:45+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold4: running started pid 44135
- 2026-12-10T11:11:22+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold2: completed 473s
- 2026-12-10T11:11:22+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold0: running started pid 44454
- 2026-12-10T11:12:23+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold3: completed 444s
- 2026-12-10T11:12:23+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold1: running started pid 44504
- 2026-12-10T11:16:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold4: completed 453s
- 2026-12-10T11:16:18+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold2: running started pid 44135
- 2026-12-10T11:18:48+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold0: completed 446s
- 2026-12-10T11:18:48+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold3: running started pid 44454
- 2026-12-10T11:20:42+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold1: completed 499s
- 2026-12-10T11:20:42+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold4: running started pid 44504
- 2026-12-10T11:26:09+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold2: completed 590s
- 2026-12-10T11:26:09+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold0: running started pid 44135
- 2026-12-10T11:28:24+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold4: completed 461s
- 2026-12-10T11:28:24+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold1: running started pid 44504
- 2026-12-10T11:29:22+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-SHAPE|fold3: completed 634s
- 2026-12-10T11:29:22+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold2: running started pid 44454
- 2026-12-10T11:35:12+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold0: completed 543s
- 2026-12-10T11:35:12+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold3: running started pid 44135
- 2026-12-10T11:38:17+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold1: completed 593s
- 2026-12-10T11:38:17+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold4: running started pid 44504
- 2026-12-10T11:39:03+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold2: completed 581s
- 2026-12-10T11:42:35+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold3: completed 443s
- 2026-12-10T11:43:51+01:00 - exploratory|LSTM|H5+S-GEO+S-VIS-minus-S-VIS|fold4: completed 335s
- 2026-12-10T14:11:40+01:00 - incident|memory_2026-12-09T18:03: completed resolved: MLR worker 8917 resumed 2026-12-10 01:21 (slot A) and finished all 85 MLR folds at 05:26; no fold lost (atomic checkpoints); supervisor.py added for adaptive concurrency
- 2026-12-10T14:11:40+01:00 - performance|amendments: verified fold-claim locks, worker pools, 1-thread torch lanes (bitwise identical, equivalence_LSTM_H1_fold0.json), order-fixed RF sum (bitwise n_jobs-independent, equivalence_RF_njobs.json), supervisor; MPS rejected
- 2026-12-10T14:11:40+01:00 - training|all_folds: completed all 1,310 fold tasks of 8 families finished 2026-12-10 11:44; no failed queue invocation
- 2026-12-10T14:11:40+01:00 - evaluation|full_1000reps: verified 335 cells, 413 comparisons, 0 pending/failed; rerun after status-summary fix reproduced model_comparison.csv and comparisons.csv byte-identically
- 2026-12-10T14:11:40+01:00 - audit|leakage: verified history, features, population (1,825 checkpoints, all arms), neural, xgb: all pass
- 2026-12-10T14:11:40+01:00 - audit|audit1_reference_models: verified 99/99 pass incl. new check K (HNB refit from definition)
- 2026-12-10T14:11:40+01:00 - audit|audit2_reference_metrics: verified pass after audit amendments (ECE bin-edge convention, numerical ties); production unchanged
- 2026-12-10T14:11:40+01:00 - interpretability|permutation_importance: completed neural (MLP, LSTM; reproduction 0) and count (HNB-hist-T, RF-mix; reproduction 0)
- 2026-12-10T14:11:40+01:00 - report|figures_tables_pdf: completed 13 figures, 28 required tables, 29-page PDF visually checked
- 2026-12-10T14:11:48+01:00 - training|all_folds: completed all 1,085 fold tasks (HMM 30, HNB 185, LSTM 220, MLP 225, MLR 85, RF 195, SMARKOV 60, XGB 85) finished 2026-12-10 11:44; they wrote 1,825 variant checkpoints; no failed queue invocation
- 2026-12-10T14:19:39+01:00 - caffeinate: completed caffeinate -dims pid 7110 stopped 2026-12-10 after the full assignment (training, evaluation, audits, report, tests 816 passed, manifest, snapshot comparison)
- 2026-12-10T14:19:39+01:00 - final|snapshot_and_manifest: verified post snapshot = pre except new experiment-9 untracked paths; manifest 1,825 checkpoints; tests 816 passed
