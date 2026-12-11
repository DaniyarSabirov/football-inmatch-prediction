"""Repository-state snapshot for the unified benchmark audit (pre- and post-audit).

Records, without modifying anything:
- Git state (branch, HEAD, status);
- SHA-256 of the canonical dataset, its manifest, every stored out-of-fold prediction file and
  stored fold model of the canonical experiments, and of every configuration file;
- a tree hash (path + SHA-256 of every file) of every historical result directory;
- SHA-256 of the 668 DEVELOPMENT raw files listed by the canonical baseline run
  (final-test raw files are never opened);
- for ``data/raw`` as a whole: file count, total size, newest modification time, from
  file-system metadata only (``os.stat``; contents are not read).

Usage: python scripts/unified_benchmark/snapshot_repository_state.py <output.json>
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_RESULT_DIRS = [
    "results/markov_hmm_pilot", "results/markov_hmm_cost_sensitive_v2", "results/context_aware_event_prediction_v3",
    "results/logistic_regression_f0_2026-11-17", "results/canonical_baselines_actions15_360current_v1_2026-11-19",
    "results/xgboost_experiment5_actions15_360current_v1_2026-11-20",
    "results/xgboost_experiment5b_h2_actions15_360current_v1_2026-11-21",
    "results/logistic_h5_experiment6a_actions15_360current_v1_2026-11-23",
    "results/mlp_h5_experiment6b_actions15_360current_v1_2026-11-23",
    "results/lstm_h5_experiment6c_actions15_360current_v1_2026-11-25",
    "results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26",
    "results/audit_experiments6a_6b_2026-11-24", "results/audit_experiment6c_2026-11-26",
    "results/investigation_360_taxonomy_2026-11-18", "results/aerial_lost_k4_investigation_2026-11-19",
]
DATA_FILES = [
    "data/interim/canonical_task/actions15_360current_v1/observations.parquet",
    "data/interim/canonical_task/actions15_360current_v1/manifest.json",
    "data/interim/xgboost_experiment5/oof_predictions.parquet",
    "data/interim/xgboost_experiment5b/oof_predictions_h2.parquet",
    "data/interim/logistic_h5_experiment6a/oof_predictions_mlr_h5.parquet",
    "data/interim/logistic_h5_experiment6a/fold_models_mlr_h5.npz",
    "data/interim/mlp_h5_experiment6b/oof_predictions_mlp_h5.parquet",
    "data/interim/mlp_h5_experiment6b/fold_models_mlp_h5.npz",
    "data/interim/mlp_h5_experiment6b/fold_models_mlp_h5.pt",
    "data/interim/lstm_h5_experiment6c/oof_predictions_lstm_h5.parquet",
    "data/interim/lstm_h5_experiment6c/fold_models_lstm_h5.npz",
    "data/interim/lstm_h5_experiment6c/fold_models_lstm_h5.pt",
    "data/interim/random_forest_h5_experiment7/oof_predictions_rf_h5.parquet",
    *[f"data/interim/xgboost_experiment5/XGB-{fs}_fold{k}.ubj" for fs in ("F0", "H5") for k in range(5)],
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(d: Path) -> dict:
    files = sorted(p for p in d.rglob("*") if p.is_file())
    lines = "".join(f"{p.relative_to(d)}:{sha256_file(p)}\n" for p in files)
    return {"n_files": len(files), "tree_sha256": hashlib.sha256(lines.encode()).hexdigest()}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(out: Path) -> None:
    snap = {"created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "git": {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "head": git("rev-parse", "HEAD"),
                    "status_porcelain": git("status", "--porcelain").splitlines()},
            "data_files": {}, "config_files": {}, "historical_result_dirs": {}}
    for rel in DATA_FILES:
        p = ROOT / rel
        snap["data_files"][rel] = sha256_file(p) if p.exists() else None
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        snap["config_files"][str(p.relative_to(ROOT))] = sha256_file(p)
    for rel in HISTORICAL_RESULT_DIRS:
        snap["historical_result_dirs"][rel] = tree_hash(ROOT / rel)
    listing = ROOT / "results/canonical_baselines_actions15_360current_v1_2026-11-19/raw_source_hashes.csv"
    rows = list(csv.DictReader(listing.open()))
    raw_root = ROOT / "data/raw/statsbomb/data"
    mism = [r["file"] for r in rows if sha256_file(raw_root / r["file"]) != r["sha256"]]
    snap["development_raw_files"] = {"n_files": len(rows), "n_matches": len({r["match_id"] for r in rows}),
                                     "n_mismatch_vs_baseline_listing": len(mism), "mismatches": mism}
    n, size, newest = 0, 0, 0.0
    for dirpath, _, names in os.walk(ROOT / "data/raw"):
        for name in names:
            st = os.stat(os.path.join(dirpath, name))
            n, size, newest = n + 1, size + st.st_size, max(newest, st.st_mtime)
    snap["data_raw_metadata"] = {"n_files": n, "total_bytes": size,
                                 "newest_mtime": datetime.fromtimestamp(newest, timezone.utc).astimezone().isoformat(timespec="seconds")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"wrote {out}: development raw mismatches {len(mism)}, data/raw files {n}, newest mtime {snap['data_raw_metadata']['newest_mtime']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
