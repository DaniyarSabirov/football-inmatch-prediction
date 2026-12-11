# Causal preprocessing audit (experiment 8)

**Question.** Do the orientation and team-identity corrections use information that is not
available at the observation time of the current event (future snapshots or future events)?

## 1. Existing corrections

| Correction | Module | Uses later records? | Valid for prediction? |
|---|---|---|---|
| Problem A geometry (snapshot rotated vs its own event location) | `orientation_correction.classify_orientation` | no: own record only | yes |
| Problem A temporal refinement, offline | `resolve_uncertain_with_neighbors(causal=False)` | **yes**: anchors up to 5 records AFTER | no |
| Problem A temporal refinement, causal | `resolve_uncertain_with_neighbors(causal=True)` | no: earlier anchors only | yes |
| Display resolution of UNCERTAIN snapshots (renderer) | `orientation_resolution.display_orientation_results` | **yes**: copies in any order, camera side from the whole period, reviewer decisions | no (visualisation only) |
| Broadcast / camera orientation (Problem D) | `broadcast_orientation` | **yes**: whole-period votes | no (display only; never needed for actor-relative features) |
| Reference-team normalisation (Problem B) | `team_normalization` | no: first 360 event of the match | yes, but **not needed** (experiment 8 is actor-relative) |
| Team identity, offline | `team_identity._resolve_offline` | **yes**: both neighbours, later copies | no |
| Team identity, causal | `team_identity._resolve_causal` | no: records 0..k in event order | yes |

**Offline paths.** The offline paths are legitimate for retrospective visualisation, but they would
leak future information into features.

**Prior verification.** The production dataset already separated the two paths on 2026-10-27, and
the causal path passed a truncation test (`results/ml_data_integrity_final_2026-10-27/`).

## 2. What experiment 8 uses

- **Imported unchanged:** `resolve_causal_orientations` and
  `resolve_match_team_identity(..., causal=True)` are imported unchanged; no historical code was
  modified.
- **Problem B not used:** no reference-team normalisation and no camera / broadcast orientation are
  used. Features are computed in the raw event frame of the current event, corrected only by the
  causal Problem-A decision.
- **Unresolved snapshots:** if the causal orientation is UNCERTAIN, all freeze-frame features are
  NaN and `snapshot_orientation_unresolved = 1`. This affects 37 rows.
- **Unresolved points:** if a point's team is UNRESOLVED causally, it belongs to neither set and is
  counted in `visible_unresolved_player_count`. This affects 3,484 rows with at least one such point.

## 3. How much would a non-causal correction differ?

On the 568,908 canonical rows that overlap the production dataset (`tables/quality_lineage_vs_production.csv`):

| Quantity | Rows | Share |
|---|---:|---:|
| offline orientation ≠ causal orientation | 34 | 0.00006 |
| offline orientation resolved with later records | 41 | 0.00007 |
| offline identity counts ≠ causal counts | 2,796 | 0.00491 |
| experiment-8 causal orientation = production causal orientation | 568,908 | 1.000000 |
| experiment-8 teammate count + actor = production causal teammates (actor-flag rows) | | 0.999972 |
| experiment-8 opponent count = production causal opponents | | 0.999940 |

- **Size of the effect:** the future-dependent corrections would change about 0.5 % of rows,
  mostly through team identity.
- **Not used:** experiment 8 does not use them.
- **Residual difference to production:** the 0.003–0.006 % differences come from the actor-exclusion
  rule (location match / borrowed snapshots) and from rows with 2 actor flags. The production
  dataset counts every point flagged as teammate; experiment 8 removes the actor explicitly.

## 4. Verification of causality of the experiment-8 features

1. **Truncation test** (`test_features_invariant_to_truncating_the_future`, real Tier B match).
   - Method: features are extracted from the full match and from the match truncated right after
     an event, for 6 cut points.
   - Result: the cut event and every earlier event have identical features (bit-identical, NaN
     patterns included).
2. **Future perturbation** (`test_features_invariant_to_perturbing_future_snapshots`).
   - Method: every later snapshot is rotated, every later teammate flag inverted and every later
     event location moved.
   - Result: no feature of any event up to the cut changes.
3. **Allowed information:** the features use the event's own `location` (not an outcome field), its
   own snapshot and earlier records only.
   - Never used: outcome, end_location, recipient, related_events, duration, possession ids, target
     fields, or `*_offline` columns.
   - Grep check: none of these fields is read in `src/spatial_experiment8/extraction.py`.
4. **Event order:** the event order is the StatsBomb `index` (period, index). The 33 known pairs
   whose timestamps run backwards are therefore handled by index, not time.

## 5. Residual limitations

- **Copies of later snapshots:** a snapshot that is a copy of a LATER event's snapshot cannot be
  recognised as a copy at its own time. It keeps its raw team reading. This is the documented price
  of strict causality.
- **Identity rules:** the causal identity rules (copy groups, goalkeeper continuity) are heuristics
  validated in earlier project work. Experiment 8 re-verifies their causality, not their accuracy.
- **Event location vs actor point:** the annotated event location is itself an annotation. It
  coincides with the freeze-frame actor point on 97.3 % of rows (exactly) and is not an independent
  measurement.
