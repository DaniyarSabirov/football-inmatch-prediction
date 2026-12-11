# Mathematical foundation (experiment 8)

The definitions below are our own. They are implemented in `src/spatial_experiment8/geometry.py`,
`extraction.py` and `registry.py`, and checked by `tests/test_spatial_experiment8_geometry.py`.

## 1. Notation

| Symbol | Meaning |
|---|---|
| e_t | class of the current canonical event (15 classes, canonical order) |
| e_{t+1} | the target: class of the next canonical event in the same (match, period) sequence |
| H_w | (e_{t−w+1}, …, e_t); positions before the sequence start are `<START>` (id 15). H1 = e_t, H2 adds e_{t−1}, H5 adds e_{t−4..t−1} |
| a_t | reference ("actor") point: the annotated location of the current event |
| p_{t,i} | location of visible player i in the current freeze frame |
| T_t | visible teammates of the actor, excluding the actor |
| O_t | visible opponents |
| V_t | visible-area polygon of the current snapshot |
| P | the nominal pitch [0, 105] × [0, 68] m |
| s_t | the spatial feature vector (registry) |
| D(a, r) | closed disc of radius r around a |

Prediction tasks:
- baseline: P(e_{t+1} = k | H_w);
- spatial model: P(e_{t+1} = k | H_w, s_t).

S-GEO alone is P(e_{t+1} = k | s_t). It has **no event-history input** (not even e_t) and is
therefore not called H0.

## 2. Coordinate systems

**StatsBomb units (SB).** The event `location` and the 360 coordinates lie on a fixed nominal
120 × 80 grid.
- The event's own team attacks toward x = 120 in every period (StatsBomb specification; verified in
  `coordinate_system_audit.md`).
- y = 0 is the attacker's left.
- SB units are not metres.

**Actor-team frame.**
- *Event location:* the raw event location is already in the acting team's frame.
- *Freeze frame:* a 360 freeze frame is in the frame of the event it was recorded for. About 2.6 %
  of canonical snapshots are stored rotated by 180° (Problem A); `orientation_correction`
  documents this.
- *Rotation:* the **causal** orientation decides NORMAL / ROTATED_180 / UNCERTAIN. A rotation maps
  every point and every polygon vertex by ρ(x, y) = (120 − x, 80 − y). It is the same isometry for
  all elements, so the snapshot stays internally consistent.
- *Not used:* no reference-team normalisation is used.
- *Defensive events:* the frame is relative to the ACTOR's team. For defensive events (Pressure,
  Interception, Block, Duel, …) the actor's team is usually not the possession team. The attacked
  goal is the goal the actor's team attacks.

**Nominal metres.** The transform is M(x, y) = (105 x / 120, 68 y / 80) = (0.875 x, 0.85 y).
- It is a declared affine approximation onto a 105 × 68 m pitch.
- It is applied to a_t, to every p_{t,i}, to the goal posts (105, 30.6) and (105, 37.4) (from
  SB (120, 36), (120, 44)), and to every vertex of V_t.
- M is anisotropic: distances in metres are taken AFTER transforming, never by scaling SB
  distances.
- Areas scale by the constant 0.875 · 0.85 = 0.74375 under M, so area *fractions* such as
  visible_area_fraction_of_pitch are invariant to it.
- The nominal goal width is 6.8 m. It is the transform of StatsBomb's 8 SB, not the regulation
  7.32 m; we keep the consistent transform and state the difference.

## 3. S-ACTOR

With a_t = (x, y) in metres and g = (105, 34):
- distance to goal: ‖a_t − g‖₂;
- distance to goal line: 105 − x;
- distance to touchline: min(y, 68 − y);
- distance to longitudinal centre line: |y − 34|;
- third: 0 if x < 35, 1 if 35 ≤ x < 70, 2 otherwise;
- zone: 3 · third + channel, where channel = 0 if y < 15.3 m, 1 if 15.3 ≤ y ≤ 52.7 m, 2 otherwise.
  The channel boundaries are the penalty-area side lines y = 18 and 62 SB.

**Goal opening angle.** With u = p_L − a_t and v = p_R − a_t,

  θ(a_t) = atan2(|u × v|, u · v) ∈ [0, π],   u × v = u_x v_y − u_y v_x.

- atan2 is used instead of arccos(u·v / (‖u‖‖v‖)) because arccos loses precision near 0 and π.
- θ = π on the goal line between the posts and θ = 0 on the goal-line extension outside them.
- θ is undefined (NaN) when a_t coincides with a post.
- θ is not the bearing to the goal centre, φ = atan2(34 − y, 105 − x). φ is the direction to the
  goal; θ is the width of the goal as seen from a_t.
- Test: θ equals the law-of-cosines value arccos((‖u‖² + ‖v‖² − w²)/(2‖u‖‖v‖)), w = 6.8, on random
  points, and θ = 2 atan(3.4/11) at 11 m in front of the centre.

## 4. Player sets and roles

**Point roles.**
- Freeze-frame points with a valid location get the team resolved by the CAUSAL team-identity
  procedure.
- T_t holds points of the actor's team, O_t points of the other team.
- UNRESOLVED points belong to neither set and are counted in visible_unresolved_player_count.
- Goalkeepers are included in both sets. Diagnostic columns with suffix `_excl_gk` drop them for
  the opponent set.

**Actor exclusion.** The actor is removed from T_t:
- the points flagged `actor` and resolved to the actor's team;
- if there is no such point, the teammate nearest to a_t within 1 SB unit.

In a snapshot borrowed from the other team's event, the `actor` flag marks that event's actor, an
opponent, and the point stays in O_t.

**Empty sets.**
- An empty set gives NaN for every distance, centroid and shape statistic (an unobserved player is
  never a player at distance 0).
- Counts of an empty set are 0. They are observed counts in the visible area.

## 5. S-LOCAL and S-DIRECTIONAL

For S ∈ {T_t, O_t}, let d_i = ‖p_i − a_t‖₂ in metres.
- nearest(S) = min_i d_i (NaN if S = ∅);
- mean3(S) = mean of the three smallest d_i (NaN if |S| < 3, i.e. undefined rather than averaged
  over fewer);
- within_r(S) = #{i : d_i ≤ r} for r ∈ {5, 10, 15} (closed disc);
- ahead(S) = #{i : x_i > x(a_t)} and behind(S) = #{i : x_i ≤ x(a_t)}, so ahead + behind = |S|;
- nearest_forward(S) = min over i ahead of d_i;
- goal corridor: Δ_t = closed triangle(a_t, p_L, p_R). visible_opponents_in_goal_corridor =
  #{i ∈ O_t : p_i ∈ Δ_t}, using a sign test of the three edge cross products with tolerance 1e-9.
  A degenerate triangle (a_t on the goal line) contains no point. This is a geometric region, not
  evidence of a feasible shot or pass.

## 6. S-SHAPE

For a non-empty S with n points:
- centroid c = (1/n) Σ p_i;
- length = max x − min x; width = max y − min y;
- RMS dispersion √((1/n) Σ ‖p_i − c‖²);
- convex-hull area by Andrew's monotone chain plus the shoelace formula. Duplicates and collinear
  points give area 0, as do 1–2 points. An empty set gives NaN.
- actor distance to centroid ‖a_t − c‖.

All shape statistics describe the VISIBLE subset only, hence the `visible_` prefix.

## 7. S-VIS

- visible_area_fraction_of_pitch = Area(V_t ∩ P) / Area(P).
  - V_t ∩ P is computed by Sutherland–Hodgman clipping against the convex rectangle P (exact for a
    convex window).
  - Areas use the shoelace formula.
  - V_t must be simple, with no properly crossing edges; otherwise the polygon features are NaN and
    visible_area_invalid = 1.
- local_visible_fraction_r = Area(D(a_t, r) ∩ V_t ∩ P) / Area(D(a_t, r) ∩ P).
  - Disc–polygon areas are EXACT, via the Green's-theorem decomposition
    Area(D ∩ Q) = |Σ_edges A(D ∩ triangle(a_t, v_i, v_{i+1}))| with signed triangle areas.
  - Each term is split at the circle intersections into straight pieces (½ u × v) and circular
    sectors (½ r² · atan2(u × v, u · v)).
  - The denominator uses the same routine with Q = P, so a disc cut by the touchline or the goal
    line is normalised correctly.
  - Tests check closed forms (full, half and quarter disc; circular segment r² acos(d/r) − d√(r²−d²))
    and grid integration with tolerance 2 %.
- actor_inside_visible_area = 1[a_t ∈ closed V_t], with boundary tolerance 1e-7 m.
- Missingness indicators: snapshot_orientation_unresolved and visible_area_invalid.

## 8. Models

**XGBoost.** Additive trees with the multiclass softmax objective (multi:softprob), 15 outputs in
canonical order, missing values handled natively. Probabilities are recomputed in float64 from the
margins by a stable softmax.

**Multinomial logistic regression.** z_k = b_k + w_{k,H}ᵀ h_t + w_{k,S}ᵀ φ(s_t), and
P(y = k | ·) = exp(z_k − max_j z_j) / Σ_j exp(z_j − max_j z_j).
- φ is fitted on the training partition only: a missing indicator per feature that is missing in
  training, mean imputation, standardisation, and one-hot zones.
- The objective is scikit-learn's: F = (1/n) Σ_i [log Σ_j e^{z_ij} − z_{i,y_i}] + ‖W‖²/(2Cn).
- F is strictly convex in W. b is unpenalised and identified up to a common constant, which does
  not change any probability.
- Gradient: ∂F/∂W = Xᵀ(P − Y)/n + W/(Cn) and ∂F/∂b = 1ᵀ(P − Y)/n.
- It is minimised by L-BFGS-B, with the float64 max-abs gradient ≤ 10⁻⁶ as the convergence
  criterion.
- It is genuinely multinomial: one softmax over 15 classes, not one-vs-rest.

## 9. Metrics

- **Strict log loss:** L = −(1/N) Σ log p_{i,y_i} (natural log). It is +∞ if any p_{i,y_i} = 0;
  this is never hidden.
- **Clipped log loss:** a labelled sensitivity value only (clip at float64 ε).
- **Brier:** UNSCALED multiclass, (1/N) Σ_i Σ_k (p_ik − 1[y_i = k])² ∈ [0, 2], as in the unified
  benchmark.
- **Accuracy and F1** are computed from argmax decisions.
- **AP** is computed one-vs-rest with scikit-learn's step-wise definition.
- **Δ_spatial** = L(history-only) − L(history + spatial). The relative improvement is
  Δ_spatial / L(history-only).
- **Bootstrap:** a paired cluster bootstrap over the 304 matches, with 1,000 replicates and seed 7
  (the same draws as every canonical experiment). Each replicate recomputes the pooled
  (observation-weighted) metric from per-match sufficient statistics. 95 % intervals are
  percentile intervals.
- **Match-weighted difference:** the mean over matches of per-match log-loss differences, reported
  separately.
- **Limitation of the intervals:** the bootstrap treats matches as exchangeable and ignores the
  uncertainty of the hyperparameter choice and the dependence between folds.
