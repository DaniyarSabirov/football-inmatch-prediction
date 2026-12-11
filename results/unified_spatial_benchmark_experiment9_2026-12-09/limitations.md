# Experiment 9: limitations

This file mirrors report section "Limitations" (`report/sections/limitations.tex`). Its companion table is `tables/not_applicable_and_limitations.csv`.

1. **Cross-validated, not held-out, estimates.**
   - Every number is an out-of-fold estimate on the 304 Tier-B matches.
   - The 83 final-test matches were not used, so no result here is a final held-out confirmation.
2. **HMM convergence.**
   - In 15 of the 30 HMM fits, Baum–Welch stopped at the 200-iteration cap without meeting the absolute tolerance 1e-6. The log-likelihood is about 7e5, and the relative change was about 1e-12.
   - The objective was monotone.
   - The HMM is exploratory and clearly worse than the Markov chain.
3. **MLR convergence.**
   - Nine MLR folds reused from Experiment 8 (H1+S-GEO and H5+S-GEO) end with a float64 gradient norm of 1–6e-6, against a criterion of 1e-6.
   - Experiment 8 showed that a Newton polish changes its comparisons by at most 2e-6 nats.
   - All 85 MLR folds trained in Experiment 9 converged.
4. **FusionHead epoch cap.**
   - In 5 of the 35 spatial-only FusionHead folds, early stopping did not trigger before the 60-epoch cap (best epoch 56–60).
   - These fits may be slightly under-trained.
5. **RF-orig strict loss.**
   - Unsmoothed forests give infinite strict loss in 23 of the 31 configurations.
   - RF-mix, the registered remedy, is the RF variant used for inference. Its λ ranges from 1e-6 to 0.1; λ ≥ 1e-2 occurs only in the spatial-only configurations and H1+S-ACTOR.
6. **Registered versus selected LSTM candidate.**
   - Selecting by early-stopping loss would pick LSTM candidate 0 over the registered candidate 1. Candidate 0 is 0.0017 nats better at H5+S-GEO.
   - The primary analysis keeps the registered candidate.
7. **Exploratory analyses are unadjusted.** This covers:
   - leave-one-group-out;
   - the goalkeeper and complete-case analyses;
   - the HMM and SMARKOV comparisons;
   - the neural sensitivity arms.
8. **Bootstrap resolution.**
   - With 1000 replicates, p = 0 means that no replicate had the opposite sign. The attainable minimum is about 0.001.
9. **Snapshot coverage.**
   - 10.1 % of rows have at least one missing S-GEO value. Missingness is modelled explicitly.
   - The complete-case analysis confirms the conclusion.
10. **Execution amendments mid-run** (`performance/README.md`).
    - Bitwise equivalence was verified for the torch thread count and the RF `n_jobs`.
    - MLR kept `VECLIB_MAXIMUM_THREADS=2` throughout.
    - Wall times were measured under contention. One MLR fold's time includes a pause of about 7.3 h (18:03–01:21).
11. **Hardware.**
    - All neural models were trained on CPU.
    - MPS was rejected because its training trajectory differs from CPU training, and the MLP has no deterministic MPS backward pass.
12. **Hybrid naive Bayes misspecification.**
    - The HNB results show the failure of the conditional-independence assumption with correlated spatial columns.
    - An independent refit (audit 1, check K) verifies that this is not an implementation defect.
