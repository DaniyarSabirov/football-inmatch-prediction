# Notation and terminology audit (15 Dec 2026)

**Scope.** I read or grepped these sources:
- the progress report (`reports/progress_2026_12_15/Bachelor_Thesis_Progress_Report_2026-12-15.tex`);
- the canonical protocol (`docs/canonical_prediction_protocol.md`);
- the thesis chapters `docs/thesis/00–10`;
- the unified-benchmark audit documents (`results/unified_benchmark_audit_2026-12-07/*.md`);
- the Experiment 9 documents and registry;
- the docstrings of `src/unified_spatial_experiment9/models_neural.py`, `registry.py` and `src/sequence_models/canonical_task.py`.

**Not exhaustive.** Every one of the ~200 historical `.md` and `.tex` files was not read line by line. The list below covers every collision found by targeted greps for the symbols named in the task (order, w, h, K, k, c, S, T, C, m, λ, α, E_t/e_t, ids). Other occurrences may exist; the migration map lists the files that need a full read before any migration.

Nothing was edited. Historical files are listed for information only.

## 1. The six alleged report errors (A–F)

The full table is in `claim_verification_matrix.csv`. Summary:

| ID | Verdict | Location (progress report `.tex`) | Affects results? |
|---|---|---|---|
| A Markov order | VERIFIED | l.462 §4.3 "order-$(w-1)$ chain"; l.817 §7.1 "order-4 contexts" | No, documentation only |
| B softmax zero | PARTIALLY VERIFIED | l.585–586 §4.8 | No; XGB has no zeros |
| C exp(ΔL) | ChatGPT correct; report wording imprecise ("average") | l.725–726 §6.1 | No |
| D Naive Bayes cause | VERIFIED (over-claimed causality) | l.99–101 exec. summary; l.971–972 §7.4 | No; interpretation only |
| E score state as temporal | VERIFIED | l.106, l.395, l.1202 | No |
| F "accuracy" in nats | VERIFIED | l.1022 §7.6 | No |

**The same errors appear in earlier repository documents.** These are historical and must not be edited:
- **A:** `results/unified_benchmark_audit_2026-12-07/feature_definitions.md` l.94 ("order 4"), `limitations.md` l.34, `executive_summary.md` l.48. Also the provenance string "unified refit, order-4 back-off" in `model_comparison.csv`.
- **D:** `results/unified_spatial_benchmark_experiment9_2026-12-09/limitations.md` l.43.

**Where the convention is already correct.**
- `docs/thesis/05`, `06`, `07` and the name `markov2` use the correct convention: H2 is second order.
- `docs/thesis/02` and `docs/thesis/03` call H1 "first order".
- So the repository is internally inconsistent, and the order-(w−1) wording is the minority usage.

## 2. Symbol collisions (verified occurrences)

| Symbol | Meanings in use | Where | Risk |
|---|---|---|---|
| `w` | window length (H_w); MLR weight vector `w_c`; thesis 02 weight matrix `W` | report §3.1, §4.5; docs/thesis/02 l.19 | Medium: Exp 10 will write `w` next to weights |
| `h` | LSTM hidden state `h_t`; XGBoost hessian `h_i`; ChatGPT's proposed history length | report §4.8, §4.10; models_neural.py docstring | High if ChatGPT's `h` is adopted |
| `m` | Markov min context count (20); boosting round index; ChatGPT's Markov order | report §4.3, §4.8 | Medium |
| `K` | number of classes (15), used consistently | protocol, thesis 02, code `K = len(CLASSES)` | None (good) |
| `k` / `c` | class index: `c` in protocol and thesis 02; `k` in ChatGPT and some audit docs | protocol l.36–44; model_definitions.md | Low |
| class ids | 0-based in code and CSV (`symbol_id`, `target_id`); 1-based `c = id + 1` in protocol math | protocol l.44 | Medium in per-class tables |
| `S` | spatial group names (S-GEO…); HMM hidden states `S`/`s_t`; ChatGPT spatial vector `S_t` | report §3.2, §4.4 | Medium |
| `T` | number of RF trees; sequence length; XGB leaves `T`; HNB temperature (-T variants); ChatGPT temporal vector `T_t` | report §4.6–4.8, §4.7; Exp 9 variant names `HNB-*-T` | High: "-T" already means *temperature-scaled* in Exp 9 variant names |
| `C` | transition counts `C_{a,c}`; sklearn MLR inverse regularisation `C = 10`; ChatGPT context `C_t` | docs/thesis/02 l.78; Exp 8/9 config | Medium |
| `λ` | XGB L2 (`reg_lambda`); RF-mix mixing weight; Lagrange multiplier | report §4.7, §4.8 | Medium |
| `α` | Lidstone pseudo-count; HMM forward variable `α_t(i)` | report §4.2, §4.4 | Low |
| `π` | class prior; HMM initial distribution | report §4.1, §4.4 | Low |
| `M` | HMM emission matrix; number of boosting rounds | report §4.4, §4.8 | Low |
| `f` | fold index; tree function `f_r` | report §5, §4.8 | Low |
| `E_t` vs `e_t` | protocol and thesis 02 use upper-case `E_t`; report, Exp 7 and ChatGPT use lower-case `e_t` | protocol §1; docs/thesis/10 | Low (random variable vs realisation) |
| `V` | vocabulary size: 15 in Exp 7 docs; 16 (with `<START>`) in `models_neural.py` | docs/thesis/10; models_neural.py l.39 | Medium: two different values |
| `F0` / `H1` | the same event-only representation; F0 is the historical Exp 4 (scenarioD15) name | protocol l.268; report | Low; keep F0 only for historical quotes |
| History order | oldest-first `(e_{t−w+1},…,e_t)` in code and docs; newest-first `(e_t,…,e_{t−h+1})` in ChatGPT's proposal | feature_definitions.md l.26 | Medium: one-hot column layout and LSTM step order depend on it |

## 3. Concept confusions checked (task §2 list)

| Pair | Finding |
|---|---|
| Event index vs physical time | **No conflict yet.** `t` is always a sequence position, because no physical time has been used. Exp 10 must introduce `τ_t` (seconds) and never write "time t" for the index. |
| History length vs Markov order | **Inconsistent** (Issue A). |
| Feature configuration vs model family | **Consistent:** `MODEL|CONFIG`, e.g. `XGB|H5+S-GEO`. Exception: Exp 9 variants `HNB-*-T` (T = temperature) clash with a future `+T` (temporal) configuration suffix. |
| Event sequence vs temporal sequence | The report says "'temporal' information in this report means the ordered event history" (l.107). This must change once physical-time features exist. Proposal: "sequential" for H_w, "temporal" only for physical time. |
| Spatial vs temporal distance | **No conflict yet:** only spatial distances exist. Proposal: `d_{ij,t}` for spatial distance and `Δτ` for time gaps; never write "distance" for a time gap. |
| Number of classes vs observations | **Consistent** (K = 15 vs N rows). |
| Predicted probability vs predicted class | **Consistent:** `p̂` vs argmax. |
| Parameters vs hyperparameters | Mostly consistent. MLR `C = 10` is called a "regularisation parameter" in places: a hyperparameter. |
| NLL vs mean log loss | Evaluator CSV columns are `strict_nll` (a MEAN per row, in nats) and `strict_total_loglik` (a SUM). The report writes "log loss" for the mean. The proposal keeps 𝓛 = mean negative log-likelihood per row. |
| Strict vs clipped | **Consistent:** strict 𝓛 can be +∞; clipped uses ε = 2.22×10⁻¹⁶. |
| Regularisation vs smoothing | Lidstone α (additive smoothing) vs λ / C (penalty) are kept apart in the code, but not always in prose. |
| Temporal features vs match context | **Inconsistent** (Issue E). |
| Normalisation and stability | Neural softmax runs in float64 at inference (`models_neural.py` docstring); XGB returns its own probabilities. Issue B wording. |
