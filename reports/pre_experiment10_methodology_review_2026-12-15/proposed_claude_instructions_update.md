# Proposed addition to `CLAUDE.local.md` (NOT applied — requires approval)

Proposed new section, to be inserted after "## Canonical prediction task":

```markdown
## Notation and terminology (approved <date>; mandatory for new documents)

- Follow `docs/mathematical_notation_standard.md` and `docs/model_and_feature_terminology.md`
  in every new document, docstring, figure label and report. Do not rewrite historical
  documents; quote them as "historical notation" and record corrections in
  `docs/errata_*.md`.
- Event index t is never "time". Physical time is τ (seconds, period-relative); gaps are
  Δτ_{t,i} = τ_{t−i+1} − τ_{t−i} (lag i = 1 is the most recent).
- Windows are oldest-first H_t^{(w)} = (e_{t−w+1},…,e_t); w counts the current event.
  A chain conditioning on H_t^{(w)} has order w (the implementation is a back-off chain of
  maximum order w). Never write "order-(w−1)".
- Class index c ∈ {1,…,K}, K = 15; code ids are 0-based (c = id + 1). Tables state which.
- Symbols reserved: w window, β_c MLR coefficients, λ L2 penalty, α Lidstone pseudo-count,
  n_min back-off minimum count, κ temperature, q_t HMM state, v fold index.
- Information types: "sequential" = H_w; "spatial" = S-*; "temporal" = physical-time T-*;
  "match context" = G-* (score state is never temporal).
- Configuration suffix +T means physical-time features (aligned T_w unless written T^(h));
  S means S-GEO unless another group is named.
- Log loss is reported as mean nats per row, labelled strict or clipped. exp(Δ𝓛) is a
  geometric-mean likelihood ratio. Never call a log-loss difference "accuracy".
- Softmax outputs are positive in exact arithmetic only; always report the count of exact
  zeros from the evaluator.
- Causal claims (e.g. why a model fails) require an experiment that isolates the cause;
  otherwise write "consistent with".
- Temporal features: windows and counts are defined by StatsBomb index (records with
  index < index(e_t)), never by timestamp alone; never use τ_{t+1}, duration, actual period
  length or possession ids.
```

**Rationale.** These rules come straight from the confirmed errors A–F and from the collisions in `notation_audit.md`.
