# Model and feature terminology registry

**Status.** Adopted 2026-12-15 (decision D-N2). Source proposal: `reports/pre_experiment10_methodology_review_2026-12-15/proposed_model_and_feature_terminology.md`. Column names below are the implemented `temporal_v1` names (`src/temporal_experiment10/features.py`).

## 1. Core terms

| Term | Definition | Do not use for |
|---|---|---|
| **Canonical observation** | One row of `observations.parquet` for task `actions15_360current_v1`. | raw StatsBomb record |
| **Raw record** | One StatsBomb event JSON object, including Ball Receipt*, companions and Half Start. | "event" without qualification |
| **Eligible row** | A canonical observation with a target in the same sequence and a usable 360 snapshot of the current event. Tier B has N = 690,147. | — |
| **Sequence** | All canonical observations of one (match, period). Targets never cross sequences. | possession |
| **Family** | The model class: FREQ, MARKOV, SMARKOV, HMM, MLR, NB, HNB, RF, XGB, MLP, LSTM, FusionHead. | configuration |
| **Variant** | A family plus a fixed estimation rule, e.g. RF-orig, RF-mix, HNB-hist-T. | — |
| **Configuration** | An input set, e.g. `H5+S-GEO`. Written `FAMILY\|CONFIGURATION`, e.g. `XGB\|H5+S-GEO`. | family |
| **Feature group** | A registered block of columns: S-ACTOR, S-LOCAL, S-DIRECTIONAL, S-SHAPE, S-VIS, S-DISC-*, T-CLOCK, T-GAP, T-TEMPO (Experiment 10), and the planned G-SCORE. | — |
| **Feature set** | A union of groups. S-GEO = S-ACTOR ∪ S-LOCAL ∪ S-DIRECTIONAL ∪ S-SHAPE (40 columns). | — |
| **Fold task** | Training (including any inner tuning) plus prediction of one variant × configuration × outer fold. | "fit" |
| **Fit** | One optimisation run of one model. One fold task can contain several fits (inner CV). | — |

## 2. Information types (the "spatio-temporal" vocabulary)

| Term | Meaning | Prefix |
|---|---|---|
| **Sequential (event-history) information** | The classes of the last w canonical observations, `H_w`, which is ordinal position only. | `H1`, `H2`, `H5` |
| **Spatial information** | Features of the current event's 360 snapshot. | `S-*` |
| **Temporal (physical-time) information** | Features computed from timestamps `τ`: the clock and inter-event times. | `T-*` |
| **Match context** | The game state derived from past events, e.g. score difference. This is **not** temporal. | `G-*` |

**"Temporal" in older documents.** The progress report used "temporal" for `H_w`. From Experiment 10 onwards:
- use **"sequential"** for `H_w`;
- use **"temporal"** only for `T-*`.

## 3. Names

| Use | Do not use | Reason |
|---|---|---|
| H1 (event-only, current class) | F0 (except when quoting Exp 4, historical) | One name per representation |
| MARKOV\|H_w = "back-off chain of maximum order w" | "order-(w−1) chain" | Issue A |
| H_w+S | H_w+S-GEO+S-VIS | S = S-GEO by default; name S-VIS explicitly when used |
| H_w+T | — | T = T_w (aligned) |
| H_w+T^(5) | — | Design C probe: 4 gaps regardless of w (explicit superscript) |
| HNB-hist-T, HNB-gauss-T (temperature) | "+T" for temperature | The `+T` suffix is reserved for time |
| mean log loss (nats) / strict / clipped | "accuracy", "error" for log loss | Issue F |
| geometric-mean likelihood ratio `exp(Δ𝓛)` | "average likelihood ratio" | Issue C |
| T-MARKOV [T-DISC] | "semi-Markov"; "T-MARKOV\|H_w+T" read as using T_w | T-MARKOV is a back-off chain whose context includes one discretised temporal state: a fixed gap bin of Δτ_{t,1} (w ≥ 2) or the stoppage indicator (w = 1); it is not a semi-Markov process and does not use T_w (errata 2026-12-28 D20, D21) |
| SMARKOV [S-DISC-ZP], ST-MARKOV [S-DISC-ZP × T-DISC] | "Markov + S-GEO" | discretised spatial (and temporal) state; not the continuous S-GEO representation |
| Δ𝓛_T, Δ𝓛_{T\|S} (positive = improvement) | "gain" without a sign convention | — |

## 4. Temporal feature groups (Experiment 10, `temporal_v1`)

All gaps are computed between **canonical observations** of the same sequence, in StatsBomb `index` order.

| Group | Columns | Definition | Causal? |
|---|---|---|---|
| **T-CLOCK** | `t_period_2`, `t_period_3`, `t_period_4` (one-hot; period 1 is the reference) | period of e_t | yes |
| | `t_tau_s` | τ_t | yes |
| | `t_in_stoppage` | 1[τ_t > ν_p] | yes (nominal ν_p, not the actual period length) |
| | `t_stoppage_elapsed_s` | max(0, τ_t − ν_p) | yes |
| **T-GAP(w)** | `t_gap_lag{i}_log` for i = 1…w−1 | ℓ_{t,i} = log(1 + Δτ_{t,i}/1 s) | yes |
| | `t_gap_lag{i}_zero` | 1[Δτ_{t,i} = 0]; 0 when the gap is missing | yes |
| **T-TEMPO** (exploratory only) | `t_nprev_{W}s` for W ∈ {5, 10, 30} | number of canonical observations with index < index(e_t), same sequence, and τ ≥ τ_t − W | yes, if index-based |
| | `t_exposure_{W}s` | min(W, τ_t) | yes |
| **G-SCORE** (separate future experiment, D-E13; not implemented) | `score_diff`, `goals_for`, `goals_against` | from past Shot outcome = Goal and Own Goal records, team from `event.team` | yes |

**Excluded features.**
- `match_minute`: equal to the period offset + floor(τ/60) in 100% of development records, so redundant.
- `period_progress`: the causal version is a rescaling of τ; the actual-length version leaks.
- `mean gap`: equal to D/(w−1), so redundant.
- T-POSS: StatsBomb possession ids are forbidden.
- Any `τ_{t+1} − τ_t`, `duration` or `n_skipped_raw_events`.

**Status of the groups in Experiment 10 (D-E4).** T-CLOCK and T-GAP are primary; T-TEMPO is exploratory only; T-POSS is excluded.

## 5. Interpretation caveat for temporal features

StatsBomb timestamps are annotation products. Inter-event gaps partly encode how annotators record events (for example, structural zero gaps between companion records, and gaps that depend strongly on the class pair of consecutive events), not only the physical dynamics of play. An improvement in log loss from `T-*` features shows that the timestamps carry predictive information under this data-generating process; it is **not** evidence that a model represents physical football dynamics.
