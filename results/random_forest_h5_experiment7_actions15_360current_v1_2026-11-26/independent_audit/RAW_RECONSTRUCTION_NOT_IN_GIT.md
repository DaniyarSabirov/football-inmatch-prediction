# raw_reconstruction_60_matches.csv: kept locally, not in Git

- **What.** Row-level output of the raw-JSON reconstruction in section 1 of
  `scripts/verify_random_forest_h5_experiment7.py`: 135738 eligible rows of 60 complete Tier B matches,
  with event ids, classes, positions and edge-case flags.
- **Size.** 17 MB, about 5 times the 6C equivalent. It is not needed to reproduce any result.
- **Checksums.** SHA-256 `f4fda51d53c4223fcf6e6e3606e6aa9a2ca1da96cece7a4fc5b6bb89330ddb0c`. The hash is also recorded in `../checksums_supplementary.json`.
- **Summary.** The compact summary is in `audit_checks.csv` (section 1: 60 matches, 135738 rows, every
  check PASS, with stratum counts).
- **Reconstruction.** The file is regenerated deterministically (match sample seed 20261127) by
  `.venv/bin/python scripts/verify_random_forest_h5_experiment7.py`. That run requires the local raw
  StatsBomb data, which is never published.
- **Preserved copies.** The file is kept in the local working copy and in the verified backup
  `football-inmatch-prediction-exp7-backup-20261129T215006`.
