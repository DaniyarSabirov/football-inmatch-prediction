# Errata: Experiment 10 final report v1.0

This is the errata for `results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report.tex`
(v1.0, 2026-12-16).

**Corrected version.** `Experiment10_Final_Report_v1.1.{tex,pdf}` is in the same directory. v1.0 is kept
unchanged.

**Effect on results.**
- **No** numerical result, classification or conclusion of Experiment 10 changes.
- All entries are documentation or interpretation corrections.
- They were identified by the external audit (A1–A7) or by the independent verification of that audit (E8).
  See `external_audit_response.md`.

| ID | v1.0 location | v1.0 text | Correction | Source |
|---|---|---|---|---|
| E1 | §Models, LSTM (lines 228–235) | p̂ = softmax(W u_t + b) | The fusion head has a hidden layer: a_t = ReLU(W_1 u_t + b_1), z_t = W_2 Dropout_{0.1}(a_t) + b_2, p̂_t = softmax(z_t). u_t = [h_t; φ([s_t; t_t])], with φ column-wise. Temporal features enter only the head, not the recurrent steps. | A1 |
| E2 | same | "over the event-type embeddings" | One-hot input over 16 symbols (15 classes + START). No embedding layer. 2-layer LSTM with 64 units, inter-layer dropout 0, zero initial state. | A1 |
| E3 | lines 123, 201 | y_{t+1} | y_t (:= e_{t+1}) | A2 |
| E4 | lines 175, 182 | z_{t,i} = 1[Δτ_{t,i} = 0] | o_{t,i} (z_{t,c} is reserved for logits) | A2 |
| E5 | lines 245–254 | T-MARKOV state q_t | ζ_t (q_t is reserved for the HMM state) | A2 |
| E6 | line 199 | intercept β_{c0} | b_c | A2 |
| E7 | lines 283–288 | multiplicity k_{b,j}; summed match NLL S_j | m_{b,j}; Λ_j | A2 |
| E8 | line 688 | "The class pair (y_{t−1}, y_t) … (10A feature cards)" | "The (previous, current) class pair (e_{t−1}, e_t) … (pre-Experiment-10 temporal data audit, `reports/pre_experiment10_methodology_review_2026-12-15/temporal_data_audit.md`)" | independent verification |
| E9 | §Models, MLP (lines 221–222) | "Adam with learning rate 10⁻³" | AdamW (decoupled weight decay λ_wd = 10⁻⁴ on weight matrices and embeddings only; biases not decayed), β = (0.9, 0.999), ε = 10⁻⁸, η = 10⁻³. The same optimizer is used for the LSTM. | A3 |
| E10 | (not stated in v1.0) | — | The neural preprocessor φ is fitted on all outer-training rows, **including** the early-stopping matches. It uses unsupervised statistics only and never the outer validation fold. This is a limitation of early-stopping independence, not leakage. The configuration comment in `configs/unified_spatial_benchmark_experiment9_v1.yaml` line 44 ("fitted on the fit partition") contradicts the code (`scripts/unified_spatial_experiment9/run_worker.py` line 320). The code is authoritative. The registered YAML is not edited. | A4 |
| E11 | §MLR convergence (lines 619–622) | "changed 𝓛 by ≤ 2×10⁻⁶ nats, 1,500 times smaller … Non-convergence cannot plausibly explain the result" | "In analogous Experiment 8 fits, Newton polishing changed the pooled validation 𝓛 by about 1.7×10⁻⁶ and the per-fold 𝓛 by at most 4.5×10⁻⁶. This is empirical evidence on different fits, not a bound. C2(MLR) = 0.0030 is about 670 times the largest per-fold change, and both arms are cap-terminated alike, so non-convergence is unlikely to explain the result." | A5 |
| E12 | §Statistics | (not stated) | p-values are resolution-limited: min p = 2/1001 with B = 1000. The practical-relevance rule uses the unadjusted 95% lower bound. Inference is conditional on the fitted models. Bonferroni simultaneous lower bounds (all > δ) are added **as a labelled post-hoc sensitivity analysis**; the registered rule is unchanged. | A6 |
| E13 | §Unified comparison (lines 663–664) | "within the neural seed range, so no ranking claim is made" | Kept. Added a post-hoc paired comparison: MLP − XGB at H5+S+T is +0.0008 to +0.0014 across 3 seeds, with 95% CIs excluding 0 and 90% CIs inside ±δ. XGB is lower in every seed, but the two are practically equivalent at the registered margin. This comparison is not registered. | A7 |
| E14 | §Unified comparison | (not stated) | Post hoc: T-MARKOV H2+T (1.0580) beats MARKOV H5 (1.0669) by 0.0089, 95% CI [0.0080, 0.0099]. | A7 |

## Addendum, 2026-12-17: notation-only revision v1.2

**Corrected version.** `Experiment10_Final_Report_v1.2.{tex,pdf}` is in the same directory as v1.1.
- v1.0 and v1.1 are kept unchanged.
- The source of these corrections is finding 2 of the final audit (`final_audit_response_2026-12-17.md`).
- **No** number, classification or conclusion changes.

| ID | v1.1 location | v1.1 text | Correction (v1.2) |
|---|---|---|---|
| E15 | Summary (line 54), §Statistical analysis (lines 310, 319), remarks (lines 348–349), post-hoc sensitivity (line 396), §Resources (line 811) | B = 1000 bootstrap resamples; denominator B + 1 | n_boot = 1000; denominator n_boot + 1. B is reserved for the Brier score (`docs/mathematical_notation_standard.md`). This also supersedes the "B = 1000" wording of E12. |
| E16 | §Models, MLP and LSTM (lines 239, 254, 260, 262); §Limitations (line 824) | preprocessing φ; u_t = [h_t; φ([s_t; t_t])] | Preprocessed blocks s̃_t and t̃_t; u_t = [h_t; s̃_t; t̃_t]. φ is reserved for the window one-hot φ(H_t^{(w)}). This supersedes the φ wording of E1 and E10. |
| E17 | §Statistical analysis (line 314) and notation (line 154) | Λ^A_j − Λ^B_j; Δ𝓛(A → B) | Λ^{(1)}_j − Λ^{(2)}_j; Δ𝓛(m → m′). A denotes the HMM transition matrix and B the Brier score. |
| E18 | throughout | p̂ | p (predicted probability p_{t,c}, as in the standard). |
| E19 | §Limitations (line 833) | "Not studied: … post-hoc calibration …" | Post-hoc calibration was not applied. A diagnostic temperature κ was estimated on the out-of-fold predictions only (§Calibration investigation) and was not used for any reported metric. |
