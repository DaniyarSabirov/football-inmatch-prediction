# Experiment 9 — experimental protocol (unified spatial benchmark)

Registered configuration: `configs/unified_spatial_benchmark_experiment9_v1.yaml`
(SHA-256 in `registration.json`, copy in `registered_config_v1.yaml`), registered 2026-12-09 before any new
outer-fold prediction existed. One documented amendment (HNB-…-T calibration variants, 16:40, after the fold-0
smoke run only). Task: **actions15_360current_v1** (canonical, unchanged).

## 1. Data and rows
- Rows: the 690,147 canonical evaluation rows of the unified benchmark
  (`results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet`), i.e. every Tier-B
  development event with a usable 360 snapshot of the CURRENT event (Protocol B), StatsBomb `index` order,
  period 5 excluded, no cross-period / cross-match targets, Ball Receipt* excluded. 304 matches.
- Targets: next event in the 15-class `actions15` taxonomy (K1–K3 companion rules).
- Splits: experiment 2's five match-grouped outer folds. All hyper-parameters / temperatures / λ are selected
  from the outer-training matches only (nested inner CV over the 4 other folds, the OOB rows of the training
  forest, or the 6B/6C stopping subset of the training matches).
- Final-test matches (83, `results/markov_hmm_pilot/split_manifest.json`): never loaded; every loader asserts it.

## 2. Notation
- `e_t` current event, `H_w = (e_{t-w+1}, …, e_t)` history window (START padding), `s_t` current snapshot.
- `φ(s_t)`: spatial features of experiment 8 (feature table SHA-256 registered): S-GEO = S-ACTOR (9) +
  S-LOCAL (10) + S-DIRECTIONAL (7) + S-SHAPE (14) = 40 columns; S-VIS = 10 columns (incl. 2 missingness indicators).
- `L_m(c)`: strict out-of-fold log loss (nats) of model variant m on configuration c over the 690,147 rows.
- `Δ_{m,w} = L_m(H_w) − L_m(H_w + S-GEO)` (positive = space helps), `R_{m,w} = 100 · Δ_{m,w} / L_m(H_w)` (%).
- S-DISC (count models only; fixed cut points, nothing learned): ZONE = `actor_pitch_zone` (9 levels),
  PRESS = `opponents_within_5m` ∈ {0, 1, ≥2, missing} (4), ZP = zone × 4 + press (36).

## 3. Feature configurations (31 + 9 discrete + none)
3 history-only (H1, H2, H5); 7 spatial-only (each group, S-GEO, S-GEO+S-VIS); 15 history × single group
(H_w + G); 6 history × complete (H_w + S-GEO, H_w + S-GEO + S-VIS). Discrete: S-DISC-q and H_w + S-DISC-q
(q ∈ ZONE, PRESS, ZP). `none` = FREQ. Compatibility rules (`registry.compatibility`) decide which (variant,
configuration) cells are applicable; inapplicable cells are reported as `not_applicable` with the reason.

## 4. Model families and variants (primary protocol)
| family / variant | protocol |
|---|---|
| FREQ, MARKOV, NB | unified benchmark predictions, re-used after exact verification |
| XGB | experiment-8 primary protocol (θ_A, rounds by nested inner CV); 28 cells re-used from experiment 8 |
| MLR | experiment-8 primary (C = 10, LBFGS + Newton polish, float64 gradient check) |
| MLP | 6B candidate F: [128, 64], dropout 0.1, wd 1e-4, lr 1e-3; input [one-hot(H_w); φ(s_t)] |
| LSTM | 6C candidate F: 2 × 64 LSTM over one-hot events (state reset per window), late fusion `[h_t; φ(s_t)]` → 64 ReLU → 15 |
| FusionHead | the LSTM's fusion head on φ(s_t) alone (spatial-only cells; not an LSTM) |
| neural training | AdamW (0.9, 0.999, 1e-8), batch 512, ≤ 60 epochs, patience 5 on the 6B/6C stopping matches (10 % of outer-training matches, seed base 20261123), 2 torch threads, deterministic algorithms |
| RF-orig / RF-mix | 200 trees (4 × 50, independent seeds), min_samples_leaf 20, sqrt features; RF-mix = (1−λ) p_RF + λ π, λ by OOB strict log loss |
| HNB-hist / HNB-gauss | hybrid naive Bayes: history positions categorical, continuous features 10 equal-frequency bins (hist) or Gaussian (gauss), counts capped at 6, α by nested inner CV |
| HNB-hist-T / HNB-gauss-T | the same joint log-likelihood, softmax(z / T), T from inner out-of-fold predictions (amendment) |
| SMARKOV | spatial Markov chain on (H_w, q): back-off over history suffixes within q, then the unified MarkovBackoff, α by inner CV, min count 20 |
| HMM | exploratory/adapted: 8-state CategoricalHMM (event or event × zone emissions), windowed filtering from the stationary distribution (or startprob at sequence start) |

One model family per process (torch never shares a process with xgboost or sklearn.ensemble).

## 5. Evaluation
- One evaluator for all cells (`src/unified_benchmark/evaluation.py`): strict and clipped (ε = float64 machine
  epsilon) log loss, Brier, accuracy, macro / weighted F1, Shot AP, per-class P/R/F1/AP and NLL contribution,
  top-label ECE / MCE and class-wise ECE (15 bins), per fold and per match.
- Paired match bootstrap: 1000 replicates, seed 7, unit = match, estimand = event-weighted mean NLL
  difference; percentile 95 % CI; two-sided bootstrap p.
- Registered Holm family (12 comparisons): Δ_{m,w} for m ∈ {MLP, LSTM, RF-mix, HNB-hist}, w ∈ {1, 2, 5}.
  This is an exploratory family relative to experiment 8 (same development matches). XGB / MLR Δ are
  experiment-8 re-analyses; everything else is descriptive.

## 6. Sensitivity / exploratory arms
Neural tuning (MLP / LSTM candidates 0 and 2 on H5, H5+S-GEO; candidate 1 = primary), neural seeds
(replicates 1, 2), RF λ by inner CV (outer forest = primary forest, only λ differs), leave-one-group-out from
H5 + S-GEO + S-VIS (MLP, LSTM, RF, HNB), goalkeeper-excluded local counts (H1 + S-LOCAL; MLP, RF, HNB),
complete-case re-analysis of the primary predictions (rows without any missing S-GEO value).

## 7. Commands
See `CONTINUATION.md` (resumption) and `../../scripts/unified_spatial_experiment9/` (`run_worker.py`,
`run_queue.sh`, `run_schedule.sh`, `evaluate.py`, `importance.py`, `make_figures.py`, `audit/*.py`,
`build_report.py`, `write_manifest.py`, `demo_predict.py`).
