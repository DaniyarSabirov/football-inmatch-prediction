# RF-H5: a Random Forest on the five-event history (experiment 7)

**Status.** Methodology and results note, 2026-11-26.

**Task.** `actions15_360current_v1` (`docs/canonical_prediction_protocol.md`).

**Notation.** This chapter uses the thesis notation specified for the experiment chapters:
- \(e_t\) is the current retained canonical event and \(e_{t+1}\) the next one (the target,
  written \(Y_t = e_{t+1}\));
- \(H_t = (e_{t-4},\dots,e_t)\) is the five-event history;
- \(V = 15\) is the number of classes, and \(c \in \{1,\dots,V\}\) a class;
- \(i = 1,\dots,N\) indexes pooled examples, and \(d = 79\) is the number of input columns.

**Mapping to earlier chapters.** Chapters 02 and 05–09 write the same objects as \(E_t\),
\(X_t\) and \(K\); they are identical quantities. The position labels in the result CSV files
(`E_t`, `E_{t-1}`, …) are the code's fixed column names and denote \(e_t, e_{t-1}, \dots\).

**New symbols.** \(B, b, T_b, A, L_b, w_{b,i}, j, m_{\text{try}}\) do not occur in the earlier
chapters.

| Item | Location |
|---|---|
| Implementation | `src/sequence_models/random_forest_h5_experiment.py`, `scripts/run_random_forest_h5_experiment7.py` |
| Lifecycle supervisor | `scripts/supervise_random_forest_h5_experiment7.py` |
| Independent audit | `scripts/verify_random_forest_h5_experiment7.py` |
| Configuration (frozen before the run) | `configs/random_forest_h5_experiment7_v1.yaml` |
| Tests | `tests/test_random_forest_h5_experiment7.py` |
| Results | `results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/README.md` |

## 1. Research question and motivation

**Question.** Given the same five-event history, how does a bagging ensemble of randomised
decision trees estimate next-event probabilities compared with the Markov chains, multinomial
logistic regression (MLR-H5), gradient-boosted trees (XGB-H5), the feed-forward network
(MLP-H5) and the recurrent network (LSTM-H5)?

**Why a Random Forest.** The five previous model families cover additive models (MLR-H5),
sequentially boosted trees (XGB-H5) and two neural architectures. A Random Forest is the
remaining standard nonparametric family. Like XGB-H5 it partitions the discrete history
space with axis-aligned splits and can represent interactions between history positions.
Unlike XGB-H5 it averages independently grown trees instead of adding trees fitted to the
gradient of a loss. It estimates probabilities by leaf frequencies, not through a softmax
of a fitted score.

**What is held fixed.** The 690,147 evaluation rows, the targets, the five outer folds and their
inner folds, the five-position history and its 79-column encoding (identical to XGB-H5 and
MLR-H5), and the metric definitions. **What is not.** The model family, its prespecified candidate
list (8 configurations, §13) and the selected configurations.

**No expected result.** The protocol, candidate list, seeds and evaluation, including the
treatment of zero probabilities (§11), were fixed before any outer-validation result existed.
A negative result is as informative as a positive one.

## 2. The H5 prediction task (unchanged)

\[
H_t = (e_{t-4}, e_{t-3}, e_{t-2}, e_{t-1}, e_t), \qquad Y_t = e_{t+1},\qquad
\text{estimate } P(Y_t = c \mid H_t),\ c = 1,\dots,V,\ V = 15 .
\]
- **What \(t\) indexes.** \(t\) is a position in the canonical event sequence of one (match,
  period). H5 means five **event positions**, including the current one. It does not mean five
  seconds.
- **`<START>`.** Positions before the start of the sequence hold the input symbol `<START>`
  (id 15). It is never a target and never an output column.
- **Rows.** All protocol rules apply: Protocol B rows (the current event has a usable 360
  snapshot; the target needs none), K1–K3 companion removal, K4 inactive, StatsBomb `index`
  order, period 5 excluded. Histories and targets never cross a period or a match.
- **Target.** The next *retained canonical* event, not necessarily the next raw record.

## 3. Input representation

\[
\mathbf{x}_t = \phi(H_t) \in \{0,1\}^{d},\qquad d = 15 + 4\cdot 16 = 79 .
\]
- **Blocks.** \(e_{t-4},\dots,e_{t-1}\): 16 columns each (15 classes and `<START>`); \(e_t\): 15
  columns. Every row has exactly one active column per block, hence exactly five ones.
- **Implementation.** `event_history.encode`, the XGB-H5 encoder, unchanged. The run verifies
  that the design equals the sparse encoding of experiment 6A on all 690,147 rows, and the
  independent audit rebuilds it from its own history construction (hash equality).
- **No ordinal encoding.** Class ids are never used as numbers. An integer column
  \(e_t \in \{0,\dots,14\}\) would let a single threshold split separate, for example,
  {Pass, Carry, …, Dribble} from {Shot, …, 50/50}. That grouping exists only because of the
  arbitrary id order. With one-hot columns every split is a question "is position \(\ell\) equal to
  class \(a\)?". Relabelling the classes only permutes columns within a block (tested).
- **Dtype.** scikit-learn converts every input to float32. For 0/1 values and the thresholds
  of 0.5 used here, this conversion is exact.

## 4. Decision trees

A classification tree \(T\) partitions the input space into **leaves** by recursive binary
splits. A node \(A\) (a set of inputs) with split feature \(j\) and threshold \(q\) has children
\[
A_L = \{\mathbf{x} \in A : x_j \le q\},\qquad A_R = \{\mathbf{x} \in A : x_j > q\}.
\]
For a binary column every non-constant split separates \(x_j = 0\) from \(x_j = 1\). scikit-learn
places the threshold at the midpoint, \(q = 0.5\). The independent audit found \(q = 0.5\) at
every internal node of the representative production trees (§21). Each input reaches exactly
one leaf, denoted \(L_b(\mathbf{x})\) for tree \(b\). The tree predicts a class distribution stored at
that leaf (§8).

## 5. Bootstrap sampling and bagging

**Training population.** \(\mathcal{D}_{\text{train}} = \{(\mathbf{x}_{(i)}, y_i)\}_{i=1}^{N_{\text{train}}}\)
are the permitted training rows of one fit: three inner folds for an inner fit, all
outer-training rows for an outer refit.

**Bootstrap.** For tree \(b\), draw indices \(I_{b,r} \sim \mathrm{Uniform}\{1,\dots,N_{\text{train}}\}\)
independently for \(r = 1,\dots,m\), with replacement. Here \(m = N_{\text{train}}\)
(`max_samples = None`). The **multiplicity** of row \(i\) is
\[
w_{b,i} = \sum_{r=1}^{m} \mathbf{1}(I_{b,r} = i),\qquad \sum_i w_{b,i} = m .
\]
- **Implementation (scikit-learn 1.9, inspected and tested).** `_generate_sample_indices` draws
  `RandomState(rs_b).randint(0, N, N)` from the tree's own random state \(rs_b\). The counts
  `bincount(indices)` are passed to the tree as **sample weights**. A row drawn three times
  therefore enters every class count with weight 3. A row never drawn has weight 0 and is
  excluded from that tree.
- **Coverage of one tree.** \(P(w_{b,i} = 0) = (1 - 1/N_{\text{train}})^{m} \to e^{-1} \approx 0.368\).
  A single full-size bootstrap therefore contains about \(1 - e^{-1} \approx 63.2\,\%\) of the distinct
  rows. This is a property of one tree. The forest as a whole uses the full training
  population: with \(B = 200\) trees, a row is missed by every tree with probability
  \(\approx e^{-200}\).
- **Isolation.** The bootstrap draws from the rows passed to `fit`, and those are exactly the
  permitted training rows (tested by intercepting `fit`). Validation and final-test rows can
  never be drawn.

**Bagging vs boosting.** A Random Forest is a bagging ensemble (Breiman 1996, 2001). Its
trees are fitted independently of each other, each to its own bootstrap sample, and their
predictions are averaged. Gradient boosting (XGB-H5, chapter 05) fits tree \(m\) to the
gradient of the log loss of the sum of the trees \(1,\dots,m-1\), and adds its output to a score
that is passed through a softmax. Here no tree corrects another, no loss gradient is used,
and no score or softmax exists.

**Row-level bootstrap vs match-grouped validation.** These are different procedures:
- **The bootstrap** resamples rows *within* a permitted training set. It is the forest's
  randomisation device.
- **Cross-validation** splits *matches* into training and validation sets (§14).
- **The match-level bootstrap** of §12 resamples *matches of fixed out-of-fold predictions* to
  quantify evaluation uncertainty.

Rows of one match are dependent, so the rows a tree did not draw (its out-of-bag rows) come
from the same matches as its training rows. Out-of-bag estimates are therefore not held-out-match
estimates. `oob_score` is disabled and plays no role in this experiment.

## 6. Random feature selection

At every node the split is searched among a random subset of the \(d = 79\) columns, drawn
afresh at that node (not once per tree). The nominal subset size (scikit-learn 1.9,
`BaseDecisionTree._fit`, inspected) is
\[
m_{\text{try}} = \max(1, \lfloor \sqrt{d} \rfloor) = 8\ (\texttt{"sqrt"}),\qquad
m_{\text{try}} = \max(1, \lfloor a\,d \rfloor) = 39\ (a = 0.5),\ 79\ (a = 1.0).
\]
- **Not exactly \(m_{\text{try}}\) features.** Constant features (common at deep nodes, where a whole
  block can be fixed) do not count towards \(m_{\text{try}}\). The search continues past
  \(m_{\text{try}}\) drawn features until at least one non-constant feature has been examined. The
  number of examined features therefore varies by node.
- **\(a = 1.0\).** Every feature is examined at every node. Only the bootstrap and random tie
  breaking then differ between trees, which makes the trees strongly correlated (candidate H).

## 7. Gini impurity and the split criterion

**Node class distribution.** For node \(A\) of tree \(b\), the multiplicity-weighted class counts and
size are
\[
C_{b,A,c} = \sum_{i:\ \mathbf{x}_{(i)} \in A} w_{b,i}\,\mathbf{1}(y_i = c),\qquad
W_{b,A} = \sum_{c=1}^{V} C_{b,A,c},\qquad p_{b,A,c} = C_{b,A,c} / W_{b,A}\quad(W_{b,A} > 0).
\]
Four node quantities must not be confused:
- **`n_node_samples`.** The number of *distinct* bootstrap-included rows in the node (rows with
  \(w_{b,i} > 0\)).
- **`weighted_n_node_samples`.** \(W_{b,A}\), which counts multiplicities.
- **\(w_{b,i}\).** The bootstrap multiplicity of a single row.
- **`tree_.value`.** In scikit-learn 1.9 it stores the **fractions** \(p_{b,A,c}\), not the counts
  \(C_{b,A,c}\). Older versions stored counts. This was verified by inspection and in a test.

**Gini impurity.**
\[
G(A) = 1 - \sum_{c=1}^{V} p_{A,c}^2 = \sum_{c=1}^{V} p_{A,c}\,(1 - p_{A,c}).
\]
\(G(A) = 0\) for a pure node. \(G\) is maximal for the uniform distribution:
\(G = 1 - 1/V = 14/15\) for \(V = 15\). Gini impurity is the tree-construction criterion only. It is not
the Gini coefficient, not entropy or cross-entropy, not the log loss, and not the
misclassification error.

**Split selection.** For a candidate split of \(A\) into \(A_L, A_R\) with weights \(W_L + W_R = W_A\),
\[
\Delta G = G(A) - \frac{W_L}{W_A} G(A_L) - \frac{W_R}{W_A} G(A_R) \ \ge 0 ,
\]
and the split with the largest \(\Delta G\) among the examined features is chosen. scikit-learn's
`min_impurity_decrease` compares the **globally weighted** decrease
\[
\Delta G_{\text{global}} = \frac{W_A}{W_{\text{root}}}\Bigl[G(A) - \frac{W_L}{W_A}G(A_L) - \frac{W_R}{W_A}G(A_R)\Bigr]
\]
with its threshold, which is 0 here. The audit recomputes \(C\), \(W\), the distinct counts, \(G\) and
\(\Delta G_{\text{global}}\) for every node of representative production trees by routing the
multiplicity-weighted training rows through the stored tree (§21).

## 8. Tree termination and regularisation

| Parameter | Value(s) | Meaning in scikit-learn 1.9 (verified) |
|---|---|---|
| `max_depth` | 8, 16, None | maximum number of edges from root to leaf |
| `min_samples_leaf` | 5, 20, 50 | every child of a split has at least this many **distinct** rows (`n_node_samples`), not this much bootstrap weight |
| `min_samples_split` | 2 | effective value \(\max(2, 2\cdot\)`min_samples_leaf`\()\) |
| `max_features` | sqrt, 0.5, 1.0 | §6 |
| `max_leaf_nodes`, `ccp_alpha`, `min_impurity_decrease`, `min_weight_fraction_leaf` | off | no pruning or weight-based limits |
| `bootstrap`, `max_samples` | True, None | §5 |
| `class_weight` | None | no class weighting, resampling or cost-sensitive training |

A node becomes a leaf when it is pure, when the depth limit is reached, when it has fewer
than \(\max(2, 2\cdot\)`min_samples_leaf`\()\) distinct rows, or when no examined feature yields a
split whose children both have at least `min_samples_leaf` distinct rows. The input space is
finite: with only 79 binary columns, a node in which all five positions are fixed cannot be
split, whatever the depth limit.

**Leaf size and probabilities.** Small leaves give high-variance leaf frequencies. In particular
they can give exact zeros for classes that are rare given the history. Large leaves pool
different histories and add bias. Deeper trees do not necessarily give a better log loss. The
search therefore varies depth and leaf size jointly (§13).

## 9. Leaf probabilities

The probability assigned by tree \(b\) to class \(c\) is the weighted class fraction of the leaf
reached:
\[
p_{b,c}(\mathbf{x}) = p_{b,L_b(\mathbf{x}),c} = \frac{C_{b,L_b(\mathbf{x}),c}}{\sum_{c'=1}^{V} C_{b,L_b(\mathbf{x}),c'}},
\qquad p_{b,c}(\mathbf{x}) \ge 0,\quad \sum_{c} p_{b,c}(\mathbf{x}) = 1 .
\]
A tree does not return a one-hot class: `DecisionTreeClassifier.predict_proba` returns the
stored leaf fractions. In scikit-learn 1.9 it returns them without renormalisation (inspected).
An earlier version of the experiment's own reference predictor renormalised the fractions,
which gave differences at the 1e-16 level. It was corrected to the installed semantics before
any experimental fit (§21).

**Classes absent from a bootstrap sample.** All trees of a forest share the forest's class set,
`classes_`, which is taken from the full training labels. A class missing from one tree's
bootstrap sample gets fraction 0 in every leaf of that tree. It is not dropped as a column
(tested).

## 10. Forest probability aggregation

\[
\hat p_c(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} p_{b,c}(\mathbf{x}),\qquad
\hat p_c(\mathbf{x}) \ge 0,\quad \sum_c \hat p_c(\mathbf{x}) = 1,\qquad
\hat y(\mathbf{x}) = \arg\max_c \hat p_c(\mathbf{x}) .
\]
- **Averaging, not voting.** The forest averages distributions. Hard voting would count the
  argmax classes of the trees,
  \(\tfrac1B\sum_b \mathbf{1}(\arg\max_{c'} p_{b,c'}(\mathbf{x}) = c)\). The two procedures differ in
  general, and they differ for the production forests (§21).
- **No softmax.** \(\hat p\) is already a distribution. A softmax would be a second,
  distorting transformation; the stored probabilities are verified not to be one.
- **Class columns.** Labels are passed as canonical ids, so `classes_` is \((0,\dots,14)\) and
  column \(c\) is class id \(c\) (verified for every fit). A class absent from a whole training set
  would receive a zero column. This never happens for the canonical folds.
- **Ties.** `argmax` returns the lowest class id, the canonical convention of `metrics.py`.
  scikit-learn's `predict` uses the same rule.
- **Determinism.** scikit-learn adds the tree outputs under a lock in thread-completion order
  (`_accumulate_prediction`, inspected). With several threads, the float64 sum order, and
  therefore the last bits, can vary between calls. All probabilities are computed with one
  thread, so the trees are added in index order and the result is bit-reproducible.

## 11. Zero probabilities and the log loss

**The problem.** A leaf frequency is exactly 0 for every class not present in that leaf. The
forest average \(\hat p_c(\mathbf{x})\) is 0 if class \(c\) is absent from the leaf of \(\mathbf{x}\) in every
tree. Softmax models (MLR-H5, XGB-H5, MLP-H5, LSTM-H5) and the additively smoothed Markov chains
never produce exact zeros. For an observation whose true class receives probability 0,
\[
-\log \hat p_{y_i}(\mathbf{x}_{(i)}) = +\infty ,
\]
and the mean log loss over any set containing it is \(+\infty\). This is not a numerical accident.
Under the log loss, a strictly proper scoring rule, a model that declares an event that
occurs to be impossible receives an unbounded penalty.

**The canonical convention.** The canonical evaluator (`evaluation_v2.log_loss_sum`, and
`metrics.py` lines 6–8: "a zero probability on the true class yields `inf` and is never clipped
away silently") does **not** clip. scikit-learn 1.9's `log_loss` silently clips to
\([\varepsilon, 1-\varepsilon]\) with \(\varepsilon\) the float64 machine epsilon
\(2.22\cdot 10^{-16}\) (inspected). That convention charges \(-\log\varepsilon = 36.04\) nats per zero.

**Pre-run evidence (permitted data only).** Before the protocol was frozen, the eight candidates
were fitted on the inner split of outer fold 0 (held = the first inner fold, 137,825 rows). The
outer-validation rows of fold 0 were never built. Candidates F, G and H (`max_features` 0.5 or
1.0) gave 13, 41 and 164 rows with a true-class probability of exactly 0. Candidates A–E gave
none on that split, but C and E produced thousands of zero entries for other classes.

**Researcher decision (2026-11-26), prespecified.**
1. **Hyperparameter selection and the headline use the unchanged canonical unclipped log
   loss.** A candidate with a zero on any inner-validation row has pooled inner log loss \(+\infty\)
   and is never selected while a finite candidate exists. Ties, including ties at \(+\infty\), go to
   the lower candidate index. If the selected forest assigns probability 0 to an observed
   outer-validation class, the headline log loss is \(+\infty\) and is reported as such.
2. **A descriptive sensitivity analysis.** It uses the scikit-learn 1.9 convention
   \(-\log \mathrm{clip}(\hat p_{y}, \varepsilon, 1-\varepsilon)\) for **all** models, with \(\varepsilon\)
   fixed in advance (not chosen from any result), and is never used for any choice. No
   comparator is affected by it: their smallest true-class probability is \(\ge 2.1\cdot 10^{-7}\).
3. **No smoothing, no calibration.** No Laplace or additive smoothing of leaves and no
   post-hoc calibration is used. Either would be a different model and needs separate
   authorisation.

**Reported diagnostics** (`zero_probability_diagnostics.csv`, per seed and fold):
- the number of exact zero entries;
- the rows whose true class has probability 0, by target class;
- the counts of true-class probabilities below \(10^{-6}, 10^{-4}, 10^{-3}, 10^{-2}\);
- the smallest positive probability;
- the clipped log loss and the share of it contributed by clipped rows;
- the dtype (float64).

Raw forest probabilities are saved unmodified.

## 12. Training objective vs selection and evaluation criteria

Three different criteria are involved, and they must not be confused:
1. **Tree construction.** Each tree greedily maximises the weighted Gini decrease at each split
   (§7). No global objective is optimised, and no gradient, learning rate, optimiser or epoch
   exists. \(B\) is the number of trees, not a number of training iterations.
2. **Hyperparameter selection.** The pooled inner-validation log loss (canonical, unclipped).
3. **Final evaluation.** The pooled out-of-fold log loss over all 690,147 rows (canonical,
   unclipped), with the secondary metrics of §15.

## 13. Hyperparameter search (prespecified)

| ID | \(B\) | `max_depth` | `min_samples_leaf` | `max_features` (\(m_{\text{try}}\)) |
|---|---:|---:|---:|---|
| A | 200 | 8 | 20 | sqrt (8) |
| B | 200 | 16 | 20 | sqrt (8) |
| C | 200 | None | 20 | sqrt (8) |
| D | 200 | 16 | 5 | sqrt (8) |
| E | 200 | None | 5 | sqrt (8) |
| F | 200 | 16 | 20 | 0.5 (39) |
| G | 200 | None | 20 | 0.5 (39) |
| H | 200 | None | 50 | 1.0 (79) |

The list is a structured subset of the configurations, not a Cartesian product:
- a depth sweep at leaf size 20 (A–C);
- smaller leaves (D–E);
- more candidate features per split (F–G);
- bagged trees with all features and large leaves (H).

Shared settings are listed in §8. The pre-freeze benchmark (§17) did not lead to any change of
the list, the number of trees or any setting.

## 14. Nested match-grouped cross-validation

- **Outer folds.** The five match-grouped folds of experiment 2, identical to experiments 5–6C
  (verified element-wise: event ids, targets, folds and histories, together with their hashes).
- **Inner folds.** For outer fold \(f\), the leave-one-inner-fold-out scheme over the other four
  folds. An inner fit is trained on three folds and scored on the held fold, so no match is ever
  in both.
- **Selection.** For each candidate, the per-row losses of its four inner fits are pooled:
  \(\sum \ell_i / \sum n\). The candidate with the smallest pooled loss is selected (§11).
- **Refit.** The selected configuration is refitted on **all** outer-training rows: once with the
  prespecified primary seed and twice with two prespecified robustness seeds. The refits predict
  the outer-validation rows. Replicate 0 is the primary result. The seeds are never chosen by
  performance, and the three forests are never averaged into an ensemble.
- **Fits.** \(5 \cdot 4 \cdot 8 + 5 \cdot 3 = 175\) fits, 35,000 trees.
- **Isolation.** The outer-validation matches never enter any inner set or any refit. Every data
  set handed to a fit is recorded (`data_access_audit.csv`). The audit reconstructs each fit's
  training and evaluation rows from the fold file and compares their hashes with those stored
  in the checkpoints.

## 15. Training population compared with the other models

| Model | Rows used to fit parameters / grow trees |
|---|---|
| RF-H5 | 100 % of the outer-training rows form the bootstrap pool of every tree (one tree's sample covers ≈ 63.2 % of the distinct rows, with multiplicities) |
| XGB-H5, MLR-H5 | 100 % of the outer-training rows |
| MLP-H5, LSTM-H5 | about 90 % (10 % of the training matches are reserved for early stopping) |

RF-H5 needs no early stopping, so no rows are held out. This makes the comparison with XGB-H5
and MLR-H5 one of equal training data. MLP-H5 and LSTM-H5 fitted their parameters on about 10 %
fewer rows. The direction and size of the effect of that difference on the comparison are
unknown: early stopping also regularises. The per-fold numbers are in
`training_population.csv`.

## 16. Reproducibility

- **Seeds.** For each forest, `random_state` is derived as
  `SeedSequence([20261123, outer, inner+1 | 0, candidate, replicate])` → uint32, the convention
  of experiment 6B. scikit-learn draws the per-tree random states from it before the parallel
  section, and they are stored for every tree. The fold seed is 20261027 and the match-bootstrap
  seed is 7, both unchanged.
- **Parallelism.** Fits run sequentially. One forest's trees are built with 4 threads; the
  benchmark showed 8 threads to be no faster on the M1's 4+4 cores. The fitted trees do not
  depend on the thread count (bit-identical trees for 4 and 8 threads, tested and
  benchmarked). Probabilities are computed with 1 thread (§10). There are no worker processes
  and no nested parallelism.
- **Checkpoints.** Every completed fit is committed atomically (temporary file, fsync, rename)
  as one compressed `.npz` file. It holds the fit's identifiers (configuration hash, dataset
  hash, fold, candidate, seed, hashes of the training and evaluation row indices, source
  digest, versions) and its held-out predictions. An outer refit's file also holds the complete
  forest as plain arrays. Files are read with `allow_pickle=False`; no pickle is ever loaded.
  A restarted run loads compatible completed fits and recomputes only missing ones. A fit that
  was interrupted before its file was committed is simply refitted, because scikit-learn's
  forests have no resumable intermediate state. Incompatible or corrupted files are refused.
- **Equality across runs.** A fresh refit reproduces the stored trees and probabilities
  bit-identically on this machine (runner and audit). Bit-identity on other platforms is not
  claimed.

## 17. Pre-freeze benchmark (inner data only)

The benchmark used the inner split of outer fold 0 (held = the first inner fold): 414,899
training rows and 137,825 evaluation rows. The outer-validation rows of fold 0 were never built
(`execution_evidence/benchmark_pre_freeze.json`).
- **Cost.** Fit times per candidate with 4 threads were 17–95 s. A peak RSS of 1.2 GB means
  memory was no constraint on the 8 GB machine.
- **Threads.** 8 threads were not faster than 4.
- **Determinism.** The trees were bit-identical for 4 and 8 threads, and dense and sparse input
  gave identical forests. Multi-threaded `predict_proba` differed by up to 4.4e-16 between
  repeated calls.
- **Tree count.** Going from 200 to 400 trees changed the inner log loss by −1.0e-4 (C) and
  −5.1e-4 (E). It also reduced the number of exact-zero rows (E: 4 at B = 25, 0 at B ≥ 200; G: 132
  → 33).
- **Decision.** \(B = 200\), the candidate list, `n_jobs = 4` and all other settings were kept
  as prespecified. The protocol was frozen (configuration SHA-256 `3b3695…f0f8`) before the launch.

## 18. Selected configurations

| Fold | Selected | Pooled inner LL | Outer LL (primary) |
|---|---|---:|---:|
| 0 | D (depth 16, leaf 5, sqrt) | 1.07816 | 1.07938 |
| 1 | C (unlimited depth, leaf 20, sqrt) | 1.07096 | 1.06419 |
| 2 | C | 1.06979 | \(+\infty\) |
| 3 | C | 1.07013 | 1.06909 |
| 4 | D | 1.07956 | 1.07653 |

**How the strict rule decided.**
- **E, F, G and H** had at least one inner-validation row with a true-class probability of
  exactly 0 in **every** outer fold: E 1–2 rows, F 28–35, G 159–172, H 619–687. Their pooled
  inner log loss was therefore \(+\infty\) throughout.
- **C** had one such row in folds 0 and 4, where D was selected.
- **Under the clipped convention** (recorded, never used), F would have ranked first in every
  fold (≈ 1.055), followed by E (≈ 1.063) and C (≈ 1.070).

The prespecified rule therefore selected the best forests **among those that never declared an
observed inner-validation event impossible**. The selected forests are not the ones that would
rank best under a clipped criterion. How F or E would perform on the outer folds is unknown: it
was not computed, and computing it would be a new variant.

## 19. Results

| Model | Log loss (canonical) | Log loss (clipped, sensitivity) | Brier | Accuracy | Macro-F1 | Weighted-F1 | Shot AP | Correct Shot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic F0 | 1.15850 | 1.15850 | 0.52249 | 0.6505 | 0.1004 | 0.5497 | 0.0336 | 0 |
| Markov 2 | 1.06807 | 1.06807 | 0.49375 | 0.6659 | 0.1204 | 0.5731 | 0.0527 | 0 |
| XGB-H2 | 1.06761 | 1.06761 | 0.49365 | 0.6659 | 0.1208 | 0.5731 | 0.0529 | 0 |
| XGB-H5 | 1.05185 | 1.05185 | 0.48798 | 0.6668 | 0.1325 | 0.5778 | 0.0769 | 12 |
| MLR-H5 | 1.10297 | 1.10297 | 0.50569 | 0.6491 | 0.1219 | 0.5579 | 0.0585 | 1 |
| MLP-H5 | 1.05267 | 1.05267 | 0.48838 | 0.6668 | 0.1302 | 0.5762 | 0.0757 | 13 |
| LSTM-H5 | 1.05147 | 1.05147 | 0.48803 | 0.6669 | 0.1298 | 0.5767 | 0.0808 | 28 |
| **RF-H5** | **\(+\infty\)** | **1.07189** | 0.49062 | 0.6659 | 0.1081 | 0.5644 | 0.0753 | 0 |

**Canonical log loss.** Under the canonical convention, RF-H5's pooled log loss is \(+\infty\),
for all three seeds. In fold 2, the primary forest assigns probability exactly 0 to the observed
class of 2 of 139,052 rows; seeds 1 and 2 do so for 1 row each. Both history–target combinations
occur only once among the 690,147 rows. Checked directly in the fold-2 outer-training rows (551,095),
each complete combination occurs 0 times, while the histories (456 and 32 rows) and the target classes
(Shot 5,798, Dribble 6,527 rows) do occur. The combinations, not the histories or classes, are unseen:
- ⟨START, START, START, START, Pass⟩ followed by a Shot;
- ⟨Duel, Clearance, Pass, Pass, Pass⟩ followed by a Dribble.

The leaf of every tree contained no example of the observed class.

**Other metrics.**
- **Fold log losses.** The other four folds are finite (1.064–1.079), above XGB-H5 in every fold.
- **Comparators.** All comparators are unchanged by clipping.
- **Brier score.** RF-H5 is better than Markov 2 and XGB-H2, worse than XGB-H5, MLP-H5 and
  LSTM-H5.
- **Decisions.** RF-H5's argmax decisions use only 6 classes. Carry is predicted 336,541 times
  for a support of 227,728, and no Shot is ever predicted; nine classes are never predicted, which
  contributes to the low macro-F1. Shot precision is then 0/0 (undefined); the reported 0 follows the
  evaluator's `zero_division = 0` convention. Shot AP (a ranking metric) is unaffected by this.

## 20. Statistical comparisons

**Definition.** \(\delta_i = \ell_i^{\text{RF}} - \ell_i^{\text{ref}}\); negative values favour RF-H5.
Match-level paired bootstrap: 1,000 resamples, seed 7,
\(\Delta^* = \sum_m a_m S_m / \sum_m a_m N_m\).

**Canonical convention.** Every difference is \(+\infty\).
- **Fold signs.** They are finite in folds 0, 1, 3 and 4, where RF-H5 is worse than XGB-H5,
  LSTM-H5 and MLP-H5 in every fold.
- **Bootstrap CIs.** The evaluator's CIs are NaN. The matrix product of multiplicities and
  per-match sums gives \(0 \cdot \infty = \text{NaN}\) for replicates that do not draw an affected
  match. This is audit finding F2.
- **Recomputed over sampled matches only** (positive multiplicity, so no \(0\cdot\infty\);
  `final_audit/`):
  - 851 of 1,000 replicates are \(+\infty\), exactly those that draw one of the two affected matches
    (theory \(1-(1-1/304)^{2\cdot304} \approx 0.865\)); 149 are finite.
  - With numpy's default linear quantile, the 2.5 % point (order statistics 25–26) is finite and the
    97.5 % point (statistics 975–976, both \(+\infty\)) is \(+\infty\).
  - The strict 95 % interval is therefore \([\,\cdot\,, +\infty)\), with no finite upper bound: for
    example \([+0.01969, +\infty)\) vs XGB-H5, \([+0.02001, +\infty)\) vs LSTM-H5,
    \([+0.01883, +\infty)\) vs MLP-H5, \([-0.03174, +\infty)\) vs MLR-H5 and \([+0.00339, +\infty)\) vs
    Markov 2.
  - No finite strict interval is reported.

**Prespecified clipped sensitivity (secondary, descriptive; never used for any choice).**

| Reference | \(\Delta\) | rel. | 95 % CI | Folds RF-H5 better |
|---|---:|---:|---|---:|
| **XGB-H5** | +0.02004 | +1.91 % | [+0.01935, +0.02080] | 0 / 5 |
| **LSTM-H5** | +0.02042 | +1.94 % | [+0.01964, +0.02128] | 0 / 5 |
| **MLP-H5** | +0.01922 | +1.83 % | [+0.01842, +0.02006] | 0 / 5 |
| **MLR-H5** | −0.03108 | −2.82 % | [−0.03244, −0.02972] | 5 / 5 |
| XGB-H2 | +0.00428 | +0.40 % | [+0.00346, +0.00512] | 1 / 5 |
| Markov 2 | +0.00382 | +0.36 % | [+0.00299, +0.00466] | 2 / 5 |
| Logistic F0 | −0.08662 | −7.48 % | [−0.08909, −0.08428] | 5 / 5 |

**Seeds.**
- **Clipped log loss.** 1.07189 (primary), 1.07203 and 1.07103 (seeds 1 and 2). Each seed's
  difference to XGB-H5, LSTM-H5 and MLP-H5 lies between +0.018 and +0.021.
- **Seed spread.** About 0.001, an order of magnitude smaller than those differences.

**Scope of the intervals.** They resample matches of fixed out-of-fold predictions. They do not
cover the uncertainty of refitting, of the overlapping training sets of the folds, of the
hyperparameter selection or of the forest randomisation. The seven pairwise comparisons are
descriptive, without multiplicity correction, and no equivalence is claimed.

## 21. Forest complexity, importance and independent verification

**Complexity.**
- **Size.** D forests: depth 16, about 1,580 nodes and about 790 leaves per tree. C forests:
  mean depth 36 (maximum 48–56) and a similar number of nodes. Every forest has about 157,000
  leaves.
- **Leaves.** Median leaf: 29 distinct rows / bootstrap weight 46 (D), and 80 / 127 (C). 52–62 %
  of the leaf class fractions are exactly 0.
- **Cost.** Fit 30–40 s with 4 threads, prediction 1.4–1.9 s per fold (1 thread), 58 MB
  pickled. The whole experiment took 6,863 s of fitting and 8,013 s wall time.
- **Not parameter counts.** Node counts are not neural-network parameter counts.

**Importance.**
- **Impurity importance.** The mean decrease in Gini, grouped by position, gives e_t 0.72–0.75,
  e_{t−1} 0.17–0.19, e_{t−2} 0.05, e_{t−3} 0.02, e_{t−4} 0.01.
- **Permutation importance** of whole position blocks (clipped; held-out; seed 11): the log-loss
  increase is e_t 0.83–0.90, e_{t−1} 0.17–0.19, e_{t−2} 0.035–0.040, e_{t−4..t−2} 0.042–0.047.
- **No conclusions about older positions.** The small values for \(e_{t-3}, e_{t-4}\) describe this
  model and encoding only. They do not show that older positions are unnecessary.
- **Interpretation.** These are associations under a correlated one-hot encoding, not causal
  effects. Block permutation can create histories that never occur in football, such as a
  `<START>` after a real event.

**Independent verification** (`scripts/verify_random_forest_h5_experiment7.py`; own code, no
production predictor). All 67 checks pass:
- **Probabilities.** An own traversal and averaging over all 15 forests reproduces every stored
  probability on all 690,147 rows (|Δp| = 0), including the unique-history caching (alignment
  checked on uncached rows).
- **Bootstrap.** All 3,000 trees' bootstrap samples were re-drawn from their stored random
  states. Root weight = \(N\), root distinct rows = distinct draws, root class fractions =
  multiplicity-weighted class shares.
- **Nodes.** For 71,105 nodes of representative trees, the multiplicity-weighted class counts,
  distinct counts, weights, Gini impurity (≤ 4.4e-16) and globally weighted impurity decreases
  were reconstructed by routing the bootstrap-weighted training rows. Every threshold is 0.5, and
  every internal and leaf node satisfies the size and depth rules.
- **Importances.** An own mean decrease in impurity equals `feature_importances_` (≤ 1.1e-16).
- **Averaging.** Averaging differs from hard voting on 8,761 of 8,761 unique fold-0 histories,
  and the probabilities are not a softmax of the averages.
- **Data.** A raw-JSON rebuild of 60 complete matches (135,738 rows) reproduces histories,
  targets and the design.
- **Selection.** All selections were recomputed from the stored per-row inner predictions.
- **Seeds and rows.** All seeds and all training and evaluation row sets were rebuilt by own code.
- **Metrics.** The metrics of all 11 models and both bootstrap conventions were recomputed.
- **Refits.** Two fresh refits are bit-identical to the stored fits.
- **Historical results.** They are unchanged.

**Final adversarial audit** (`scripts/final_audit_experiment7.py`, 34/34 PASS, written after the
67-check audit):
- training-set absence of the two zero combinations, checked directly in the fold-2 outer-training rows;
- the leaf-level cause in all 200 trees;
- the strict bootstrap over sampled matches only;
- all 160 inner fits re-scored, and the strict ranking with its rejected candidates;
- the freeze preceding every outer prediction;
- the effect of the lifecycle changes on stored outputs (none);
- a raw-JSON rebuild of 30 further matches (68,830 rows).

## 22. Scientific interpretation

**Supported by the data.**
1. **Canonical result.** Under the canonical, unclipped log loss, RF-H5 is the only model with an
   infinite score. A forest of leaf frequencies declares observed events impossible when a
   history–target combination is absent from every leaf. This happens for combinations that occur
   only once in 304 matches. This is a property of the estimator (unsmoothed leaf frequencies)
   that the softmax and smoothed models do not share.
2. **Clipped result (secondary).** Under the prespecified clipped convention, RF-H5 (1.0719) is clearly worse
   than XGB-H5, MLP-H5 and LSTM-H5 (about +0.019 to +0.020, 0 of 5 folds better, CIs far from 0).
   It is also slightly worse than Markov 2 and XGB-H2 (+0.004), which use only two events. It is
   clearly better than MLR-H5 and Logistic F0. Fold by fold, RF-H5 is worse than XGB-H5, MLP-H5
   and LSTM-H5, and better than MLR-H5, in every fold. Against Markov 2 the folds are mixed: RF-H5
   is better in fold 1 (canonical, finite) and fold 2 (clipped), and worse in folds 0, 3 and 4.
   The small pooled deficit against Markov 2 and XGB-H2 is therefore not uniform across folds.
   **The two zero rows do not explain this finite deficit.** They make the strict loss infinite,
   but without them the clipped mean would be 1.07179, still +0.0199 above XGB-H5. The deficit is
   spread over all current-event classes (item 3). This recomputation is not a metric: rows may not
   be dropped.
3. **Where the deficit comes from.** Relative to XGB-H5, every current-event class contributes
   to the deficit:
   - Pressure: 30 % (mean +0.048 on 85,965 rows);
   - Carry: 22 %;
   - Duel, Shot, Block, Miscontrol, Foul Committed: large per-row deficits (+0.07 to +0.12) on few
     rows.

   Relative to Markov 2, RF-H5 is better after Pass and Carry and worse after Pressure and Shot.
4. **Brier vs log loss.** RF-H5 has a better Brier score but a worse log loss than Markov 2. Its
   probability vectors are competitive in squared error, but the probability mass it assigns to
   the observed *rare* outcomes is too small. The log loss penalises that heavily; the Brier
   score hardly does.

**Hypotheses, not demonstrated mechanisms.**
- **Rare-class sparsity of leaf frequencies.** With 20 or 5 rows per leaf, a rare continuation
  receives a leaf frequency of 0 in many trees. Averaging 200 such trees gives small, noisy
  probabilities.
- **The strict selection rule.** It excluded the more expressive candidates (`max_features` 0.5
  or 1.0; leaf 5 at unlimited depth), which ranked best under the clipped criterion on inner data.
- **Bagging vs boosting on a discrete input space.** Boosting with a softmax and additively
  smoothed models shrink towards positive probabilities. Bagged leaf frequencies do not.

Neither smoothing nor these variants were tested, and no claim is made about their effect. The
input is five event types: the forest cannot learn spatial or long-term relationships.

## 23. Limitations

- **Input.** Five-event, event-type-only history; no spatial or contextual features.
- **Search.** A compact 8-candidate search; \(B = 200\) not fully converged (§17).
- **Probability estimation.** Unsmoothed leaf frequencies; exact zeros make the canonical log
  loss infinite. The finite comparison rests on a descriptive convention. Its threshold
  \(\varepsilon\) was fixed in advance, but any finite penalty for an impossible event is a
  convention.
- **Selection rule.** The strict rule shaped the selected configurations (§18).
- **Seeds.** About 0.001 seed variation of the clipped log loss.
- **Training population.** RF-H5, XGB-H5 and MLR-H5 used 100 % of the outer-training rows;
  MLP-H5 and LSTM-H5 used about 90 %. The effect is unknown.
- **Intervals.** The bootstrap CIs cover evaluation uncertainty only. The canonical CIs are
  undefined in the evaluator (§20).
- **Reproducibility.** Bit-identity was verified on one machine (Apple M1, macOS,
  scikit-learn 1.9.0) only.
- **Cost.** About 2.2 h for 175 fits (35,000 trees) and about 0.6 GB of checkpoints, against
  minutes for the Markov chains.

## 24. Execution, interruption and reproduction

**The run.** Run `exp7-20261126T163217-cc5a43da` was started by the detached supervisor:
- `caffeinate -d -i -w <supervisor>` held both sleep assertions (verified with
  `pmset -g assertions`) and released them afterwards;
- **one experiment attempt; all 175 fits computed in a single uninterrupted pass, 0 loaded from
  checkpoints.**

**The session interruption.** The assistant session preparing the experiment was interrupted
*before* the launch, after a first benchmark that had crashed at its final step. That benchmark
was repeated with identical model outputs. The interruption audit (`interruption_audit/`,
15 / 15 PASS) verifies:
- no checkpoint pre-dated the launch;
- each checkpoint was written once, in order, within the run window;
- the frozen protocol hashes equal the executed hashes;
- a fresh refit of the fold-2 forest reproduces its probabilities, including both zero rows,
  bit-identically.

**The audit re-runs.** The first two independent-audit attempts failed on defects of the audit
code (comparison predicates for NaN, ±∞ and CSV round-trips) and on lifecycle files edited after
the run. After correction and regression tests, only the audit stage was re-run (attempt 3: 67 / 67).
The failed attempts are preserved.

**Reproduction.** See the result README, §11.

## References

- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140.
  https://doi.org/10.1007/BF00058655
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
  https://doi.org/10.1023/A:1010933404324
- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and
  Regression Trees*. Wadsworth. (Bibliographic details not re-checked online in this session.)
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation.
  *Journal of the American Statistical Association*, 102(477), 359–378.
  https://doi.org/10.1198/016214506000001437 (DOI confirmed via a secondary listing only.)
- scikit-learn 1.9.0: `sklearn.ensemble.RandomForestClassifier`, `sklearn.tree.DecisionTreeClassifier`
  and `sklearn.metrics.log_loss`. The implementation details quoted in this chapter were verified
  by inspecting the installed source code (`sklearn/ensemble/_forest.py`, `sklearn/tree/_classes.py`,
  `sklearn/metrics/_classification.py`). Breiman's (2001) general formulation differs in
  detail from this implementation: probability averaging instead of voting, multiplicity weights,
  and the `max_features` rules.
