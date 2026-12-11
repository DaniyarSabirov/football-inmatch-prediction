# Dataset and row-count reconciliation

All counts are **Tier B (304 development matches)**, rebuilt from the raw StatsBomb JSON files by
`scripts/unified_benchmark/reconcile_dataset.py` and saved to
`tables/row_count_reconciliation.csv` and `tables/dataset_reconciliation.json`. The 83 final-test
matches are never opened (the script asserts that none of their ids appears; check
"final-test matches present = 0"). **[verified]**

## 1. From raw records to evaluation rows

| Stage | Count | Used by |
|---|---:|---|
| Raw StatsBomb records (all types, all periods) | 1,123,707 | — |
| … of the 15 vocabulary types | 800,177 | — |
| … in periods 1–4 (period 5 = penalty shoot-out excluded) | **799,951** | scenarioD15 observations (exp. 2–4) |
| scenarioD15 sequences (match × period) | 642 | |
| scenarioD15 transitions = 799,951 − 642 | **799,309** | Protocol A training rows (exp. 2–4) |
| scenarioD15 evaluation rows (target exists **and** current event has usable 360) | **701,144** | exp. 2–4 evaluation |
| Companion records removed by K1–K3 | 17,574 | K2 11,135; K1 5,832; K3 607 |
| actions15 canonical observations = 799,951 − 17,574 | **782,377** | |
| actions15 transitions = 782,377 − 642 | **781,735** | |
| actions15 observations with usable current 360 | 690,672 | |
| actions15 eligible rows (target exists **and** usable current 360) | **690,147** | canonical task: training **and** evaluation |
| … of which the target event has no 360 snapshot | 52,956 | kept (target needs no snapshot) |

The four counts the assignment asks about therefore mean:

- **799,951** — scenarioD15 *observations* (events), not rows.
- **799,309** — scenarioD15 *transitions* (observation pairs), the historical Protocol A training rows.
- **701,144** — scenarioD15 *evaluation rows* (transitions whose current event has a usable 360).
- **690,147** — actions15_360current_v1 rows; under Protocol B training rows = evaluation rows.

Why 690,672 − 690,147 = 525: an observation with a usable 360 that is the **last** observation of
its period has no target and is not a row (642 sequences; 525 of their last events have 360).
[verified by construction in the script; inference for the interpretation "last of period"]

## 2. Exact decomposition of 701,144 − 690,147 = 10,997 [verified]

| Component | Rows |
|---|---:|
| scenarioD15 evaluation rows whose **current** event is a companion (removed) | 10,916 |
|   … K2 (tackle duel paired with Dispossessed / failed Dribble) | 9,397 |
|   … K1 (Goal Keeper Shot Faced / Goal Conceded / Penalty Conceded annotation) | 973 |
|   … K3 (second record of a 50/50 pair) | 546 |
| rows whose current event becomes the **last of its period** after companion removal (its only successor was a companion) | 81 |
| rows gained by actions15 | 0 |
| **Total** | **10,997** |

The 690,147 rows common to both tasks are the same *current* events, but for **15,538** of them
the target event changed (the next record was a companion and the next canonical record is now a
different event), and for **15,491** the target *class* changed. Thus scenarioD15 and actions15
results are **not** comparable row-by-row even on the common rows.

## 3. Target alignment checks [verified]

| Check | Result |
|---|---|
| cached canonical table equals table rebuilt from raw (all columns) | true* |
| event ids unique | true |
| StatsBomb `index` strictly increasing within each sequence | true |
| every eligible row's target = next canonical observation of the same sequence | true |
| no eligible row in period 5 | true |
| every eligible row has a usable current 360 snapshot | true |
| no target crosses a period or match boundary | true |
| transitions with equal timestamps (zero gap) | 46,091 (allowed; order by `index`) |
| transitions with **decreasing** timestamp despite increasing `index` | 0 |
| observations with `has_360` but an empty freeze frame | 0 |
| final-test matches present | 0 |

\* The first run of the check reported `false`. The only difference was the representation of
missing values (NaN vs `<NA>`) in one nullable column at the 642 period-final rows; the dataset
hashes were identical. The comparison predicate was corrected to be NA-aware. This was a defect of
the *verification code*, not of the data, and is listed in `code_changes.md`.

**The target is the next canonical observation, not the next raw record.** 284,909 eligible rows
(41.28 %) have at least one raw record between the current event and the target (typically
`Ball Receipt*`, which is excluded from the vocabulary, or a removed companion). This is the
canonical definition (protocol §4), not an error, but it must be stated whenever the task is
described as "predict the next event".

## 4. Folds

Experiment 2's five match-grouped folds (verified equal to the canonical baseline split manifest
by `data.load_inputs`):

| Fold | Matches | Rows |
|---|---:|---:|
| 0 | 60 | 137,423 |
| 1 | 61 | 137,825 |
| 2 | 61 | 139,052 |
| 3 | 61 | 137,690 |
| 4 | 61 | 138,157 |
| total | 304 | 690,147 |

No match appears in two folds; every row belongs to exactly one outer validation fold, so the
out-of-fold predictions of every model cover the 690,147 rows exactly once.

## 5. Target class distribution (690,147 rows)

Pass 277,340 (40.19 %); Carry 227,728 (33.00 %); Pressure 85,509; Ball Recovery 26,560;
Block 10,585; Clearance 10,294; Dribble 8,216; Miscontrol 7,247; **Shot 7,212 (1.045 %)**;
Duel 6,851; Foul Committed 6,407; Dispossessed 6,280; Interception 6,210; Goal Keeper 3,149;
50/50 559 (0.081 %).

## 6. Canonical evaluation manifest

`canonical_evaluation_manifest.parquet` (690,147 rows; summary in
`canonical_evaluation_manifest_summary.json`) fixes, for every row: `row_id`, `match_id`,
`period`, `sequence_id`, `seq_pos`, `fold_id`, current event id / StatsBomb index / class,
target event id / class, `target_has_360`, `n_skipped_raw_events` and the H5 window
`e_tm4 … e_t`. Integrity hashes (SHA-256 of the contiguous int64 arrays):

| Array | SHA-256 |
|---|---|
| event ids | `50689e74bbdb0b6fb37f271ed8d5263d136982efd8b94de8f78b793a4d4bc41f` |
| targets | `ea39a736b663785aab0bb9e030006e9db0baa1415656f73018a142717c3044fb` |
| fold of row | `1328f02b1acb6d45c9dd8cc60d23355768362a321fbb4e9d202ef5e02ae245a5` |
| H5 windows | `b3f97e9c7e6ed0040b86735a036ecbbb216d5066830c4f338bf2f5ed9c2f0aeb` |

Every prediction file evaluated in this benchmark is checked against the manifest
(`event_id`, `match_id`, `fold_id`, `y` identical, same order) before any metric is computed
(`evaluate_all.load_proba`; `tables/feature_equivalence_verification.csv` for historical files).
