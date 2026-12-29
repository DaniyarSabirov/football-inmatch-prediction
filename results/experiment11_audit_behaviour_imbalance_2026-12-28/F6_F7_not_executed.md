# F6 and F7 — what they involve and why they were not recommended (NOT executed)

Status: neither F6 nor F7 was run. Both need an explicit, separate approval.

## F6 — new causal context features for the "own action vs opponent pressure" ambiguity

**What it would involve.**
1. **Feature card** (protocol §5). Define candidate features available at the observation time of e_t, for example:
   - the team of the current actor relative to the team of the previous events: possession-team continuity derived
     from the *event team fields*, not from StatsBomb `possession` ids, which are forbidden (credited before
     control);
   - the attacking direction;
   - the number of consecutive own-team events;
   - whether the previous canonical event was by the opponent.
2. **Leakage / truncation test.** Prove that every value depends only on records with `index < index(e_t)` plus e_t
   itself, and never on e_{t+1}, `related_events`, outcomes or durations.
3. **Training.** Train MLP and XGB on H5+S+T plus the new block (about 2–4 h). Compare per class, especially on the
   Pass/Carry vs Pressure confusions, which are 50 % of all errors.

**Why it was not recommended for now.**
- **New information.** It adds new information to the canonical feature set. Under the project rules this requires
  a feature card, a leakage test and the researcher's approval *before* any run. Running it inside the imbalance
  study would mix two questions: does the decision rule matter, and does new information matter.
- **Leakage risk.** Team and possession information has the highest leakage risk in this dataset. StatsBomb
  possession ids are credited before control, and team fields of paired / companion records can encode the outcome
  of the current action. A careful design is needed, not a pilot.
- **No imbalance treatment.** It is a feature-engineering study, not an imbalance treatment. The evidence of
  experiment 11 says it is the most promising lever for *discrimination*. It is therefore recommended as the next
  research question after the benchmark is complete, not as part of this phase.

## F7 — one confirmatory weighted-cross-entropy comparison

**What it would involve.**
1. Select γ by nested inner CV for weighted CE (MLP | H5+S+T): an inner grid of weighted refits per outer fold.
2. Apply prior correction q/w.
3. Compare, with the paired bootstrap, against (a) the unweighted model and (b) the post-hoc prior-power rule with
   γ selected by the same nested procedure (F1).
4. Cost: about 1–2 h.

**Why it was not recommended.**
- **The pilot already answers the question.** In both MLP (5 folds) and XGB (2 folds), weighting reproduced the
  post-hoc rule's decisions to within ±0.004 macro-F1, with residuals of inconsistent sign. It worsened the
  probabilities even after prior correction (+0.006 to +0.03 nats), and lowered macro AP.
- **Theory agrees.** A weighted model's population optimum is a prior shift (verified exactly for the saturated
  model). Any extra effect is a finite-sample side effect, such as fewer selected boosting rounds or a changed
  early-stopping epoch, not a systematic gain.
- **The best expected outcome is a null result.** A confirmatory test would therefore mainly confirm a negative
  result, at the cost of tuning an extra hyperparameter. F1 already delivers the decision-layer comparison with
  nested selection and no retraining.
- **When it would be worth running.** If the thesis must report a training-level imbalance method regardless (for
  example at the supervisor's request), F7 is the single, minimal, properly nested way to do it. Its outcome would
  have to be reported as confirmatory only for MLP | H5+S+T.
