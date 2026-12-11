r"""Writes results/.../reproducibility_manifest.json: environment, code/config/data hashes, every checkpoint
(arm, family, configuration, fold) with its probability hash, solver / selected hyperparameters, and the
commands to reproduce. Read-only with respect to everything else."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/spatial_features_experiment8_2026-12-08"
CK = ROOT / "data/interim/spatial_features_experiment8/checkpoints"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    code = sorted([*ROOT.glob("src/spatial_experiment8/*.py"), *ROOT.glob("scripts/spatial_experiment8/**/*.py"),
                   *ROOT.glob("tests/test_spatial_experiment8_*.py")])
    ckpts = []
    for meta in sorted(CK.glob("*/*/*/fold*/meta.json")):
        if meta.parts[-5] == "smoke":
            continue
        m = json.loads(meta.read_text())
        rec = {"arm": m["arm"], "family": m["family"], "configuration": m["configuration"], "fold": m["fold"],
               "proba_sha256": m["proba_sha256"], "config_sha256": m["config_sha256"], "seconds": round(m["seconds"], 1),
               "finished": m["finished"]}
        if m["family"] == "XGB":
            rec.update({"n_estimators": m["n_estimators"], "selected_candidate": m["selected_candidate"]})
        else:
            rec.update({"C": m["selected_C"], "converged": m["refit"]["converged"],
                        "max_abs_gradient": m["refit"]["max_abs_gradient"], "polish": m["refit"].get("polish", "lbfgs")})
        ckpts.append(rec)
    pk = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "pyarrow", "matplotlib", "PyYAML"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    man = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment": "spatial_features_experiment8", "task_version": "actions15_360current_v1",
        "git_head": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_note": "experiment-8 files are untracked (not committed); hashes below identify them",
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "packages": pk,
        "openmp_note": "one model family per process; torch never imported (runtime_incident_2026-12-08.md)",
        "configs": {p: sha(ROOT / p) for p in ("configs/spatial_features_experiment8_v1.yaml",
                                               "configs/actions15_360current_v1.yaml")},
        "feature_table": json.loads((OUT / "tables/feature_table_manifest.json").read_text()),
        "canonical_manifest_sha256": sha(ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"),
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "seeds": {"xgboost": 20261208, "bootstrap": 7, "permutation_importance": 11, "treeshap_sample": 13,
                  "pitch_examples": 20261208, "audit_reference_features": 424242, "audit_reference_bootstrap": 2027},
        "checkpoints": ckpts,
        "result_files_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.glob("*.csv"))},
        "commands": "see CONTINUATION.md",
    }
    (OUT / "reproducibility_manifest.json").write_text(json.dumps(man, indent=1))
    print(f"manifest: {len(ckpts)} checkpoints, {len(code)} code files")


if __name__ == "__main__":
    main()
