# Limitations

1. **Development data only.** All results are out-of-fold estimates on the 304 Tier B
   development matches. The 83 held-out final-test matches were not accessed. The numbers are
   therefore *model-selection-grade* evidence, not a final generalisation estimate.
2. **Nested CV is still optimistic for the *choice between families*.** Hyperparameters are
   selected inside each outer fold, but choosing the best *family/feature configuration* by
   comparing outer-fold results is itself a selection step (Varma & Simon 2006; Cawley & Talbot
   2010). Differences of the order of the bootstrap standard error should not be used to pick a
   single winner; the final test set is the place to confirm a pre-registered choice.
3. **Bootstrap intervals are conditional on the fitted models.** The match-level bootstrap
   resamples evaluation matches with the predictions held fixed; it does not include the
   variance due to retraining on different training sets (Nadeau & Bengio 2003). Seed
   sensitivity (3 refit seeds for MLP/LSTM/RF) covers optimisation randomness only.
4. **Protocol differences between families are inherited, not equalised.** XGBoost uses 20
   random candidates and inner-CV early stopping; MLP/LSTM use 8 candidates and train on 90 % of
   the outer-training matches (10 % stopping subset); RF uses 8 candidates; MLR/Markov/NB use
   one-dimensional grids. Tuning budgets therefore differ. This is documented per family
   (`model_definitions.md`, `hyperparameters.csv`); equalising them would have required
   re-running the historical experiments, which the assignment forbids changing.
5. **Grid edges.** Some selected values lie on a grid boundary (listed in `hyperparameters.csv`,
   column `at_grid_edge`). For the RF mixture remedies the inner CV chooses the smallest λ
   because the inner folds contain almost no zero true-class probabilities; the optimum is
   "as little smoothing as possible" and a finer grid would only move the value further down.
6. **Features are event types only.** No spatial, temporal, team, score-state or 360 information
   enters the models, by design of this benchmark (it isolates the contribution of event
   history). Conclusions about H1/H2/H5 do not transfer to richer feature sets.
7. **The target skips raw records.** The next canonical observation is not always the next raw
   StatsBomb record (41.3 % of rows skip at least one, mostly `Ball Receipt*`), so "next event"
   means "next event of the 15-class vocabulary".
8. **Class imbalance.** Pass and Carry account for 73 % of targets; argmax metrics (accuracy,
   macro-F1) are dominated by them and by the decision rule, not by probability quality. The
   primary criterion is the strict log loss.
9. **Higher-order Markov chains are data-limited.** The order-4 chain uses a simple
   longest-sufficient-context back-off with a fixed minimum count (20). Interpolated or
   Kneser–Ney-style smoothing could perform better; it was not tuned here.
10. **Naive Bayes** is included as a reference family; its conditional-independence assumption is
    knowingly violated by event sequences.
11. **References** marked "not re-verified online" in `references.bib` were cited from
    knowledge and should be checked against the publisher before use in the thesis.
12. **Hardware.** All training ran on a MacBook Air (M1, 8 GB) with one thread per worker; runtimes
    in `hyperparameters.csv` are wall-clock under concurrent load and are indicative only.
13. **RF selection rule.** The primary RF (experiment-7 protocol) selects by pooled *strict* inner
    log loss. This excludes every candidate with a single inner zero probability, which means all
    deep forests. On H1, only the depth-8 candidate is finite. The primary RF numbers therefore
    understate what the RF family can do (`random_forest_zero_probability_audit.md` §6–7). The
    re-selected variant `reselect_mix1e-6` corrects this, but it is a diagnostic designed after
    the primary results were seen. Only seed replicate 0 was refitted, and its selection was not
    pre-registered. A future RF experiment should fix the smoothing rule before selection.
14. **Diagnostics added after primary results.** The RF remedy variants, the RF re-selection and
    the MLR C-sweep were added after the primary results were known. They are labelled as
    variants or diagnostics and never replace a primary row. Differences between them and the
    primary models should be read as explanatory, not confirmatory.
