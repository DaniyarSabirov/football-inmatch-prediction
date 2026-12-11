"""Repository-state snapshot for experiment 8 (pre- and post-experiment).

Re-uses the unified benchmark's snapshot helpers unchanged and extends the protected set with
the unified benchmark itself (its result directory, stored predictions, code and tests), which
experiment 8 must not modify. Nothing is written outside the given output file; final-test raw
files are never opened (only the development raw files listed by the canonical baseline run).

Usage: python scripts/spatial_experiment8/snapshot_repository_state.py <output.json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.unified_benchmark import snapshot_repository_state as base  # noqa: E402

EXTRA_DIRS = ["results/unified_benchmark_audit_2026-12-07", "src/unified_benchmark", "scripts/unified_benchmark",
              "data/interim/unified_benchmark_audit/predictions", "src/sequence_models"]
EXTRA_FILES = ["src/orientation_correction.py", "src/orientation_resolution.py", "src/team_identity.py",
               "src/team_normalization.py", "src/build_statsbomb_360_dataset.py",
               "tests/test_unified_benchmark_evaluation.py", "tests/test_unified_benchmark_models.py",
               "tests/test_unified_benchmark_rf_remedies.py", "docs/canonical_prediction_protocol.md"]


def tree_hash_py(d: Path) -> dict:
    files = sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    lines = "".join(f"{p.relative_to(d)}:{base.sha256_file(p)}\n" for p in files)
    return {"n_files": len(files), "tree_sha256": hashlib.sha256(lines.encode()).hexdigest()}


def main(out: Path) -> None:
    base.main(out)                                   # historical dirs, data files, configs, raw files
    snap = json.loads(out.read_text(encoding="utf-8"))
    snap["experiment8_extra_dirs"] = {}
    for rel in EXTRA_DIRS:
        d = ROOT / rel
        # progress files of the unified benchmark are part of its record; hash them all
        snap["experiment8_extra_dirs"][rel] = tree_hash_py(d) if d.exists() else None
    snap["experiment8_extra_files"] = {rel: base.sha256_file(ROOT / rel) for rel in EXTRA_FILES}
    out.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"extended snapshot written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
