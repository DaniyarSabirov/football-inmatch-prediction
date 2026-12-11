"""Repository-state snapshot for experiment 9 (pre- and post-experiment).

Re-uses the experiment-8 snapshot (which itself extends the unified benchmark's snapshot) unchanged
and adds the experiment-8 artefacts that experiment 9 must not modify: its result directory, code,
tests, configuration, feature table and every stored checkpoint. Nothing is written outside the
given output file; final-test raw files are never opened.

Usage: python scripts/unified_spatial_experiment9/snapshot_repository_state.py <output.json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.spatial_experiment8 import snapshot_repository_state as exp8  # noqa: E402
from scripts.unified_benchmark import snapshot_repository_state as base  # noqa: E402

EXP8_DIRS = ["results/spatial_features_experiment8_2026-12-08", "src/spatial_experiment8", "scripts/spatial_experiment8",
             "data/interim/spatial_features_experiment8/checkpoints", "data/interim/spatial_features_experiment8/solver_validation"]
EXP8_FILES = ["configs/spatial_features_experiment8_v1.yaml", "configs/unified_benchmark_audit_v1.yaml",
              "configs/actions15_360current_v1.yaml",
              "data/interim/spatial_features_experiment8/spatial_features.parquet",
              "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet",
              "results/markov_hmm_pilot/split_manifest.json",
              "tests/test_spatial_experiment8_geometry.py", "tests/test_spatial_experiment8_models.py"]


def main(out: Path) -> None:
    exp8.main(out)
    snap = json.loads(out.read_text(encoding="utf-8"))
    snap["experiment9_protected_dirs"] = {}
    for rel in EXP8_DIRS:
        d = ROOT / rel
        if not d.exists():
            snap["experiment9_protected_dirs"][rel] = None
            continue
        # the experiment-8 progress lock is touched by its progress writer only; content-free, excluded
        files = sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != ".progress.lock")
        lines = "".join(f"{p.relative_to(d)}:{base.sha256_file(p)}\n" for p in files)
        snap["experiment9_protected_dirs"][rel] = {"n_files": len(files),
                                                   "tree_sha256": hashlib.sha256(lines.encode()).hexdigest()}
    snap["experiment9_protected_files"] = {rel: base.sha256_file(ROOT / rel) for rel in EXP8_FILES}
    out.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"experiment-9 snapshot written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
