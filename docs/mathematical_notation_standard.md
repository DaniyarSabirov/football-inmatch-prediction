# Mathematical notation standard

**Status.** Adopted 2026-12-15 (decision D-N1). Source proposal: `reports/pre_experiment10_methodology_review_2026-12-15/proposed_mathematical_notation_standard.md`. Implementation identifiers of the temporal block refer to `src/temporal_experiment10/features.py` (`temporal_v1`).

**Basis.** The standard starts from the public canonical protocol (`docs/canonical_prediction_protocol.md`: `E_t`, `x_t`, `K`, `c = id + 1`) and the code conventions (`w`, oldest-first windows). ChatGPT's candidate is adopted where it adds something and replaced where it collides. Changing the protocol's existing symbols would cost a migration of the public document for no scientific gain.

**Scope.**
- It applies to all NEW documents (Experiment 10 onwards).
- Historical documents stay as they are. Quotes from them keep their notation and are marked "historical notation".

## 1. Indices, sequences and time

| Symbol | Meaning | Type / dim. | Units | Range | Indexing | Example | Implementation identifier | Existing conflicting notation | Replaces (ChatGPT candidate) |
|---|---|---|---|---|---|---|---|---|---|
| `t` | position of the current canonical observation within its sequence; an **event index, not time** | integer | — | 0 … n_s − 1 | 0-based within sequence | t = 12 | `seq_pos` | "time t" in prose | `t` (same) |
| `s` | sequence = one (match, period) stream of canonical observations | id | — | — | — | 3764440/1 | `sequence_id` | `s_t` HMM state | — |
| `n_s` | length of sequence s | integer | events | ≥ 1 | — | 2,400 | — | `T` (sequence length) | — |
| `E_t` / `e_t` | class of the current event: random variable / realisation | categorical | — | {1,…,K} | — | e_t = Pass | `symbol_id` + 1 | — | `e_t` (kept for realisations) |
| `y_t` | target, defined as `y_t := e_{t+1}` | categorical | — | {1,…,K} | — | y_t = Carry | `target_id` + 1 | — | `y_t` (same) |
| `τ_t` | period-relative timestamp of e_t | real | s | [0, ≈3,560] | — | 1,379.575 | `t_seconds` (raw) | none | `τ_t` (same) |
| `Δτ_{t,i}` | i-th most recent within-window gap, `τ_{t−i+1} − τ_{t−i}` | real ≥ 0 | s | [0, 350] observed | lag i = 1…w−1; i = 1 is the latest gap | Δτ_{t,1} = 0.5 | `t_gap_lag{i}_s` (diagnostic only; models use `t_gap_lag{i}_log`) | — | `Δτ_{t,i}` (same) |
| `D_t^{(w)}` | window duration, `τ_t − τ_{t−w+1} = Σ_i Δτ_{t,i}` | real ≥ 0 | s | — | — | 8.0 | not implemented (redundant: Σ of gaps) | — | `D_t` |
| `p` | period | integer | — | {1,2,3,4} (5 excluded) | 1-based | 2 | `period` | — | — |
| `ν_p` | nominal length of period p: 2,700 s for p ≤ 2, 900 s for p ∈ {3,4} | constant | s | — | — | 2,700 | `NOMINAL_PERIOD_SECONDS` | — | — |
| `τ_0` | reference time unit inside logarithms (fixed at 1 s) | constant | s | — | — | 1 s | `TAU0_SECONDS` | implicit in `log(1+Δτ)` | — |

## 2. Inputs

| Symbol | Meaning | Type / dim. | Example | Implementation | Conflicts | Replaces |
|---|---|---|---|---|---|---|
| `w` | event-history window length (number of events, **including** the current one) | integer | w ∈ {1, 2, 5} | `window`, config names H1/H2/H5 | `w_c` weights (renamed to β_c) | `h` (rejected: clashes with LSTM state and hessian) |
| `H_t^{(w)}` | event history, oldest first: `(e_{t−w+1}, …, e_t)`; positions before the sequence start hold `∅` (`<START>`, code id 15) | sequence of w symbols | H_t^{(2)} = (Pass, Carry) | `event_history.encode` | ChatGPT newest-first ordering | `H_t^{(h)}` |
| `𝐬_t` | spatial feature vector of e_t's 360 snapshot, after training-fold preprocessing | ℝ^{d_S}; S-GEO d_S = 40 raw columns (+ missing indicators) | — | `SpatialPreprocessor` | `S` HMM states | `𝐒_t` |
| `𝐭_t` | physical-time feature vector (T-CLOCK, T-GAP); d_T = 6 + 2(w−1) for the aligned set T_w | ℝ^{d_T} | d_T = 14 for w = 5 | `temporal_columns(w)` | `T` trees, temperature | `𝐓_t` |
| `𝐠_t` | match / game context vector (e.g. score state) | ℝ^{d_G} | — | not implemented (separate match-context experiment, D-E13) | — | `𝐂_t` (C collides with counts and MLR `C`) |
| `𝐱_t` | complete encoded input `[φ(H_t^{(w)}); 𝐬̃_t; 𝐭̃_t]` | ℝ^{d} | — | — | — | `𝐱_t` (same) |
| `φ(·)` | one-hot encoding of the window, width `15 + 16(w−1)` | {0,1}^{15+16(w−1)} | width 79 for w = 5 | `onehot_columns` | — | — |
| `ℓ_{t,i}` | transformed gap, `log(1 + Δτ_{t,i}/τ_0)`; undefined (missing) when position t−i is `<START>` | real ≥ 0 | ℓ = log 1.5 | `t_gap_lag{i}_log` | — | `g(Δτ)` |
| `d_{ij,t}` | spatial distance between objects i and j in snapshot t | real ≥ 0 | — | Exp 8 registry | — | `d_{ij,t}` (same) |

**Feature-block convention.** Configuration names are written `H_w`, `H_w+S`, `H_w+T` and `H_w+S+T`, where:
- `S` = S-GEO, unless another group is named;
- `T` = the aligned temporal set `T_w` = T-CLOCK ∪ T-GAP(w) (gaps for lags 1…w−1 only, so `H1+T` has no gap);
- `T^(5)` = the design-C probe set with all 4 gaps regardless of w (exploratory, XGB only).
- **Exception for count models (errata 2026-12-28 D20):** a count model cannot take the continuous `T_w` or `S`
  blocks. Its discretised states are written in square brackets and are never presented as the same representation:
  `T-MARKOV [T-DISC]` (one state: `t_in_stoppage` at w = 1, the bin of Δτ_{t,1} at w ≥ 2), `SMARKOV [S-DISC-ZP]`
  (zone × pressure, 36 states), `ST-MARKOV [S-DISC-ZP × T-DISC]` (product state).

## 3. Outputs, models, losses

| Symbol | Meaning | Type | Notes / conflicts resolved |
|---|---|---|---|
| `K` | number of classes, 15 | integer | unchanged |
| `c` | class index, c ∈ {1,…,K}; code id = c − 1 | integer | keep the protocol's `c`; ChatGPT's `k` is allowed only in code comments |
| `N` | number of evaluation rows (eligible canonical observations), 690,147 in Tier B | integer | — |
| `n_tr` | number of training rows of a fold | integer | — |
| `n(a)`, `n(a,c)` | context / transition counts | integer | replaces `C_{a,c}`, `N_a` |
| `z_{t,c}` | logit of class c | real | — |
| `p_{t,c}` | predicted probability `P̂(y_t = c \| 𝐱_t)` | [0,1] | vector `𝐩_t` |
| `ŷ_t` | predicted class `argmax_c p_{t,c}` | categorical | — |
| `β_c`, `b_c` | MLR coefficient vector and intercept of class c | ℝ^d, ℝ | replaces `w_c` / `w_k` |
| `θ` | all learned parameters of a model | — | — |
| `ψ` | hyperparameter configuration (e.g. XGB depth, MLR `C`) | — | new; "parameters" ≠ "hyperparameters" |
| `α` | Lidstone additive-smoothing pseudo-count | real > 0 | HMM forward variable becomes `f_t(j)` |
| `λ` | L2 penalty strength (XGB `reg_lambda`) | real ≥ 0 | sklearn MLR uses `C`, which acts like 1/λ on the summed loss; RF-mix mixing weight becomes `ω` |
| `n_min` | minimum context count of the back-off chain (20) | integer | replaces `m` |
| `q_t` | HMM hidden state | categorical | replaces `S`/`s_t` |
| `ρ` | HMM initial distribution | simplex | replaces the second `π` |
| `κ` | temperature of post-hoc scaling (HNB-*-T) | real > 0 | replaces `T` |
| `n_tree`, `n_round` | number of RF trees; number of boosting rounds | integer | replace `T` and `M` |
| `g_{i,c}`, `g^{(2)}_{i,c}` | XGB gradient and second derivative | real | replace `h_i` |
| `v` | outer fold index, v ∈ {0,…,4} (0-based as in code) | integer | replaces `f` |
| `𝓛` | mean log loss (nats per row), `𝓛 = −(1/N) Σ_t log p_{t,y_t}` | real ≥ 0 or +∞ | the evaluator's `strict_nll` |
| `𝓛_ε` | clipped mean log loss: the true-class entry is replaced by `clip(p_{t,y_t}, ε, 1−ε)`, ε = 2.22×10⁻¹⁶, without renormalisation (errata 2026-12-28 D22). Exception: experiment 11's own evaluator uses `max(p, 10⁻¹⁵)`; name ε whenever `𝓛_ε` is quoted (X7) | real | `clipped_nll` |
| `Δ𝓛_T(m,w)` | `𝓛_m(H_w) − 𝓛_m(H_w+T_w)`; positive means T helps | real | — |
| `Δ𝓛_{T\|S}(m,w)` | `𝓛_m(H_w+S) − 𝓛_m(H_w+S+T_w)` | real | — |
| `B` | Brier score, unscaled: `Σ_c (p_{t,c} − 1[y_t=c])²` averaged over rows | [0,2] | — |

## 4. Rules

1. **Markov order.** A chain conditioning on `H_t^{(w)}` has order `w`. The implemented model is a variable-order back-off chain of maximum order `w`.
2. **Time versus index.** `t` is never "time". Physical time is always `τ`, in seconds.
3. **Ordering and gaps.** Windows are oldest-first. Gaps are indexed by lag `i`, and `i = 1` is the most recent gap.
4. **Log loss.** Report it in nats as a mean per row (`𝓛`), and say "strict" or "clipped".
5. **Ratios of losses.** `exp(Δ𝓛)` is a *geometric-mean* likelihood ratio. Never describe a difference in nats as "accuracy".
6. **Class ids.** Ids are 0-based in code and CSV, while `c` is 1-based in mathematics. Every table states which it uses; class names are preferred.
7. **Missing versus zero gaps.** A gap is *missing* when the earlier position is `<START>` (it never coincides with a zero gap); a *zero* gap (Δτ = 0, identical timestamps) is a valid observation flagged by `t_gap_lag{i}_zero`. The zero indicator is 0 for a missing gap.
8. **Configuration suffixes.** `+T` always means physical-time features. The historical Exp 9 suffix `-T` (temperature) is quoted only as `HNB-hist-T` and never reused.
