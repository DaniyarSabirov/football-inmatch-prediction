# Temporal data audit (development data only, read-only), 15 Dec 2026

**How it was run.**
- Script: `scripts/temporal_data_audit.py`. Outputs: `audit_outputs/temporal_audit_results.json` plus three CSVs.
- Runtime: 4.1 s wall-clock.

**Inputs.**
- `data/interim/sequence_models/event_table_development_v2.pkl`: the canonical task's configured raw cache. 1,241,255 raw records, 334 development matches.
- `data/interim/canonical_task/actions15_360current_v1/observations.parquet`: 864,108 observations; Tier B has 782,377 observations and 690,147 eligible rows.

**Final-test isolation.** The script asserts that neither input contains any of the final-test match ids from `results/markov_hmm_pilot/split_manifest.json`. Both assertions passed. No final-test record was read; only the id list was read, in order to exclude those matches.

All statements below are **verified** from these outputs unless they are marked *inference*.

## 1. Presence, format and precision

- **Presence:** `timestamp` is present for 100% of raw records (0 missing). `t_seconds` is parsed by `raw_events.timestamp_to_seconds`.
- **Format:** `HH:MM:SS.fff`, period-relative. Every period starts at 0.000 s.
- **Precision:** all records have 3 fractional digits, so the resolution is 1 ms; 99.7% have a non-zero millisecond part.
  - *Inference:* the true annotation precision is coarser than 1 ms. It is unknown, and no claim is made.
- **`minute` and `second`:** for 100% of records, `minute = offset(period) + floor(τ/60)` with offsets 0/45/90/105/120, and `second = floor(τ mod 60)`. So `minute` is redundant given (period, τ), and it is *less* precise.

## 2. Index order versus timestamp order (raw, within match-period)

- **Pairs examined:** 1,240,528 consecutive raw pairs.
- **Negative gaps: 30.** All 30 involve `Ball Receipt*`:
  - 28 are `Pass → Ball Receipt*` at the end of a half. For example, match 3764661 P1 index 1888 is at 00:46:55.485 and the Ball Receipt* at index 1889 is stamped 00:00:01.614. The receipt timestamp appears to be reset (*inference*: a provider artefact around Half End).
  - 2 are `Ball Receipt* → Half End`.
- **Effect on the canonical task:** Ball Receipt* is excluded from the task, so **0 negative gaps** occur between consecutive canonical observations on eligible rows. No clipping or repair is needed for the canonical stream.
- **Identical timestamps:** 390,155 raw pairs (31.5%). Top pairs:
  - Ball Receipt* → Carry: 241,793
  - Ball Receipt* → Pass: 36,068
  - Ball Recovery → Carry: 27,391
  - Dispossessed → Duel: 7,941
  - Foul Committed → Foul Won: 7,708

  Equal timestamps are therefore a structural feature of StatsBomb annotation (one action opens where the previous closes), not noise.

## 3. Canonical gaps on eligible rows: Δτ_{t,1} = τ_t − τ_{t−1}

| Statistic | Value |
|---|---|
| defined | 689,579 (568 undefined: first observation of a period = 0.08%) |
| negative | 0 |
| exactly zero | 41,385 (6.0% of defined) |
| median / mean / SD | 1.106 / 1.859 / 5.689 s |
| q90 / q95 / q99 / q99.9 / max | 2.86 / 4.03 / 22.4 / 78.3 / 349.6 s |
| > 30 s / > 60 s / > 120 s | 4,784 / 1,229 / 230 |

**Gaps are informative about the class pair.**
- Some pairs always have a zero gap: Ball Recovery → Carry (zero in 100% of 22,455 rows) and Dribble → Carry (100% of 5,240).
- Others are almost always zero: Duel → Pass is zero in 90.7% of 4,095 rows.
- Foul Committed → Pass has a median gap of 30.5 s (a set piece).
- The (previous class, current class) pair explains **45.4%** of the variance of log(1 + Δτ_{t,1}).
- *Inference:* a gap that reaches outside the event window partly reveals event types that the window hides. This is the core argument against Design A (see `proposed_experiment10_protocol.md` §4).

**Raw versus canonical gaps.**
- The time since the previous **raw** record has median 0.163 s, and 25% of rows are exactly 0. This is dominated by Ball Receipt* and companion records.
- The canonical gap exceeds the raw gap on 40.7% of rows. These are the rows with skipped raw records between canonical observations.
- *Inference:* the raw-record gap mostly encodes annotation structure (receipts, companions). The canonical gap is the interpretable quantity and matches the population of H_w.

**Large gaps.** All 10 inspected gaps above 120 s are stoppages:
- after `Foul Committed`, with `Foul Won`, `Injury Stoppage`, `Substitution` or `Bad Behaviour` in between;
- after a `Shot` followed by a `Goal Keeper` record (goal or restart);
- or a Pressure followed by substitutions.

See `temporal_audit_results.json` → `large_gap_examples_gt120s`. These are real game states, not errors, so **no clipping**. The log transform compresses them.

## 4. Boundaries, history availability and the clock

- **History availability:** eligible rows with ≥ 1, ≥ 2 and ≥ 4 previous canonical observations in the same sequence: 99.92%, 99.83% and 99.66%.
  - So T-GAP(5) has at least one missing lag on 0.34% of rows (2,376 rows have an undefined window duration).
  - These are the same rows where H5 already contains `<START>`.
- **Sequences are per (match, period).** Gaps never cross half-time, and τ resets to 0 at each period start.
- **Exposure:** eligible rows with τ_t < 5, 10 and 30 s number 2,303, 4,401 and 11,412 (1.65% for 30 s). Count windows are truncated there.
- **Period length** (last raw record per period, development):
  - P1: median 2,836 s, minimum 2,693 s;
  - P2: median 3,002 s;
  - P3/P4: medians 968 / 1,024 s.

  99.1% of first halves and 100% of second halves (and of extra-time periods) extend beyond the nominal length. τ/2,700 therefore exceeds 1 in stoppage time; the *actual* period length is future information.

## 5. Leakage-relevant ties

For **7.9%** of eligible rows (54,403), the raw record immediately after e_t (by index) has a timestamp ≤ τ_t. The most common such next types are Carry (29,984), Duel (10,468), Foul Won (6,057) and Pass (3,730).

A window defined by timestamp, "all records with τ ≤ τ_t", would include these **future** records and their types. **All windows and counts must be defined by StatsBomb `index`** (records with index < index(e_t)), never by timestamp alone.

## 6. Window and count summaries (eligible rows, canonical population, index-based)

- **Window duration** D_t^{(5)} = τ_t − τ_{t−4}: median 5.24 s, q95 30.5 s, max 507.9 s (2,376 undefined).
- **Previous canonical observations within W seconds:**
  - W = 5 s: median 3, mean 3.59, max 18;
  - W = 10 s: median 6, mean 6.63;
  - W = 30 s: median 17, mean 16.47, max 49.

## 7. Manual example

From `audit_outputs/manual_example_sequence_excerpt.csv` (match 3764440, P1, start of the first sequence):

```
index symbol         tau     gap_prev
5     Pass           0.438   —        (first in period: gap undefined)
7     Carry          1.534   1.096
8     Pass           1.752   0.218
...
20    Ball Recovery  18.297  3.149
21    Carry          18.297  0.000    (structural zero gap)
```

I checked by hand that `gap_prev` equals the difference of consecutive `tau` values within the sequence, and that index 6 (a Ball Receipt*) is skipped.

## 8. What could not be verified

- **True timestamp accuracy:** there is no ground truth, so it is unknown.
- **Retrospective timestamp edits:** whether StatsBomb annotators adjust timestamps using later events is **unknown** and cannot be tested with this data. Prefix and perturbation tests cannot detect it (protocol §7).
- **Final-test matches:** not audited, by design. The audit covers development matches only. Tier A was read, but the gap statistics above are computed on Tier B.
