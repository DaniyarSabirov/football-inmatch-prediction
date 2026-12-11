# Study guide: Experiment 8, spatial features for next-event prediction

This guide explains, step by step, what experiment 8 does and why. It is written for a student who
knows basic probability and Python but has not worked with football tracking data. The numbers are
in `../executive_summary.md` and `../model_comparison.csv`. This guide explains how to read them.

---

## 1. The question in one sentence

> If we already know which events happened just before, does knowing **where the players were** at
> the current event make our probability forecast of the **next** event better?

**History only.** A *history-only* model sees the last w event types (for example "Pass, Ball
Recovery, Carry") and outputs 15 probabilities, one per possible next event type.

**History + spatial.** A *history + spatial* model sees the same history plus about 50 numbers that
describe the current snapshot:
- where the actor is;
- how many opponents are close;
- how spread out the visible players are;
- how much of the pitch the camera saw.

**The comparison** is between the two models' log losses (section 5).

## 2. The data you need to understand

**Event data.** One record per on-ball action, with a type, a team, a location (x, y) and an order
index. In experiment 8:
- the order is the StatsBomb `index`, never the timestamp;
- the event types are mapped to the 15 canonical classes;
- "Ball Receipt*" is excluded.

**360 freeze frames.** For many events StatsBomb also stores:
- the positions of the players **visible in the broadcast camera** at that moment, each with
  `teammate`, `actor` and `keeper` flags;
- a `visible_area` polygon, the part of the pitch the camera saw.

Players outside the camera view are simply missing. Important consequences:
- "3 opponents within 10 m" means 3 *visible* opponents. There might be more off-camera.
- That is why the visibility features (S-VIS) exist, and why every shape feature has the prefix
  `visible_`.

**Coordinates.**
- StatsBomb uses a 120 × 80 grid in which the acting team always attacks towards x = 120. We convert
  it to a nominal 105 × 68 m pitch with x · 105/120 and y · 68/80.
- About 2.6 % of snapshots are stored rotated by 180°. A *causal* rule, which only looks at the
  current and earlier records, decides whether to rotate a snapshot back.
- Never use a rule that looks at future records. That would leak information from the future into
  the prediction.

**The canonical task** (`actions15_360current_v1`):
- 690,147 rows from 304 development matches, each with a current event that has a usable snapshot;
- 5 outer folds, split by **match**, so that the same match is never in training and test at once;
- a further 83 matches form a final test set that nobody may touch.

## 3. The features (the "spatial vector" s_t)

| Group | Intuition | Examples |
|---|---|---|
| S-ACTOR | where on the pitch the action is | distance to goal, goal opening angle, pitch zone |
| S-LOCAL | pressure and support close to the ball | nearest opponent distance, opponents within 5/10/15 m |
| S-DIRECTIONAL | what is in front of the actor | opponents ahead, opponents inside the shooting triangle |
| S-SHAPE | the shape of the visible teams | centroid, length, width, convex-hull area |
| S-VIS | how much we actually see | visible-area fraction, local visible fraction, counts |

**Exercise.** Open `../figures/pitch_local_radii.png`. Count the orange points inside each dashed
circle and check the numbers in the title. Then explain why "local visible fraction" can be < 1 even
though the circle is on the pitch.

**Goal opening angle.** The angle at the actor between the two goal posts:
θ = atan2(|u × v|, u · v), where u and v point from the actor to the posts.
- *Why atan2 and not arccos?* arccos is numerically inaccurate when the angle is close to 0 or π.
- *Check yourself:* from 11 m straight in front of the goal centre, θ = 2·atan(3.4/11) ≈ 34.3°.

## 4. The models

1. **Multinomial logistic regression (MLR).** One linear score per class,
   z_k = b_k + w_kᵀ x, and P(k) = softmax(z)_k.
   - It is easy to interpret, and it can only use features additively on the log-odds scale.
   - Spatial features are standardised with training-fold statistics only.
   - Missing values get an indicator and are mean-imputed with training-fold means.
2. **XGBoost.** Gradient-boosted trees with a softmax output.
   - It can model interactions ("an opponent within 5 m **and** in the final third").
   - It handles missing values natively.

**Tuning.** Within one family, every configuration gets the *same* tuning:
- XGBoost: fixed tree parameters; the number of trees is chosen by inner cross-validation.
- MLR: a fixed C = 10.

Without equal tuning, a difference in log loss could come from tuning luck instead of from the
features.

## 5. How the comparison is measured

**Strict log loss.** L = −(1/N) Σ log p(observed next event). Lower is better.
- It rewards confident correct forecasts and punishes confident wrong ones.
- If a model gives probability 0 to an event that then happens, L = +∞. We never hide that.

**Spatial gain.** Δ_spatial = L(history only) − L(history + spatial). Positive means the spatial
features help.

**Why a match-level bootstrap?** Events within a match are not independent: the same teams, the
same weather, the same tactics. So we resample whole **matches** (1,000 times, with replacement),
recompute Δ each time, and read the 95 % interval from the 2.5 % and 97.5 % quantiles.

**Multiple testing.** Three comparisons are registered as confirmatory: H1, H2 and H5, each against
the same history + S-GEO. The Holm correction keeps the chance of any false "significant" result at
5 %. Everything else is descriptive.

**Exercise.** Why would a row-level bootstrap give intervals that are too narrow? (Hint: count
independent units.)

## 6. Things that can go wrong, and what we did about them

| Pitfall | What it would do | Guard in experiment 8 |
|---|---|---|
| Future information in features (e.g. orientation decided with later snapshots) | inflated gain that cannot exist in live prediction | causal resolvers only; truncation and future-perturbation tests |
| Preprocessing fitted on all data | slight leakage of test-fold statistics | preprocessor fitted on training rows only; unit test |
| Unequal tuning between baseline and spatial model | gain from tuning luck | identical protocol within a family; matched refitted baselines |
| Optimiser not converged (MLR) | a "difference" that is only optimisation error | float64 gradient criterion recorded; Newton polish check (≤ 10⁻⁶ nats) |
| Three OpenMP runtimes in one process | crash or hang | one model family per process; runtime guard |
| Reading tree-gain importance as truth | biased towards high-cardinality features | permutation importance and TreeSHAP instead |

## 7. How to read the main tables

- `model_comparison.csv`: one row per model with its overall metrics. Compare rows *within a family*.
- `spatial_improvements.csv`: Δ_spatial, the relative improvement and the bootstrap interval for
  each window.
- `bootstrap_comparisons.csv`: every registered comparison. `holm_adjusted_p` is filled for C1–C3.
- `per_class_metrics.csv`: per class, `nll_contribution` is that class's share of the mean log loss.
  Differences between two models show which next-event types benefit.
- `feature_importance_results.csv`: permutation importance (the loss increase when a group is
  shuffled), centred MLR coefficients and TreeSHAP magnitudes.

## 8. Self-test questions

1. Why is "S-GEO alone" not called "H0"?
2. A feature uses the event's `end_location`. Why is that forbidden?
3. The MLR objective includes ‖W‖²/(2Cn). What happens to the coefficients as C → ∞?
4. Why is the Brier score bounded by 2 for one-hot outcomes?
5. A model has a lower log loss but a worse accuracy than another. Is that a contradiction?
6. Why must the final-test matches stay untouched even though they are "just more data"?

**Answer sketches.**
1. It contains no event history at all, not even the current event type.
2. The end location is only known after the action is completed, which is after the prediction time.
3. The penalty vanishes; with separable classes the coefficients may diverge.
4. The squared distance between two probability vectors on the simplex is at most 2.
5. No: log loss scores the whole distribution, accuracy only the top class.
6. Any decision informed by them makes the final estimate optimistically biased.
