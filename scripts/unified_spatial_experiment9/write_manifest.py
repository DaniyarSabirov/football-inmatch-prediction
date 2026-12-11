r"""Writes results/.../reproducibility_manifest.json for experiment 9: environment, code / config / data hashes,
every non-smoke checkpoint (arm, variant, configuration, fold) with its probability hash and key selections, the
re-used experiment-8 / unified-benchmark artefacts, seeds and commands. Read-only with respect to everything else."""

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
OUT = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
CK = ROOT / "data/interim/unified_spatial_experiment9/checkpoints"
KEYS = ("selected_alpha", "temperature", "selected_lambda", "best_epoch", "epochs_run", "stop_reason", "seed", "seeds",
        "selected_C", "n_estimators", "selected_candidate", "discrete", "replicate")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    code = sorted([*ROOT.glob("src/unified_spatial_experiment9/*.py"), *ROOT.glob("scripts/unified_spatial_experiment9/**/*.py"),
                   *ROOT.glob("scripts/unified_spatial_experiment9/*.sh"), ROOT / "tests/test_unified_spatial_experiment9.py"])
    ckpts = []
    for meta in sorted(CK.glob("*/*/*/fold*/meta.json")):
        if meta.parts[-5] == "smoke":
            continue
        m = json.loads(meta.read_text())
        rec = {"arm": m["arm"], "variant_dir": meta.parts[-4], "family": m["family"], "configuration": m["configuration"],
               "fold": m["fold"], "proba_sha256": m["proba_sha256"], "config_sha256": m["config_sha256"],
               "feature_table_sha256": m.get("feature_table_sha256"), "seconds": round(float(m["seconds"]), 1),
               "finished": m["finished"], "pid": m.get("pid")}
        rec.update({k: m[k] for k in KEYS if k in m})
        if "refit" in m:
            rec.update({"converged": m["refit"].get("converged"), "max_abs_gradient": m["refit"].get("max_abs_gradient")})
        ckpts.append(rec)
    pk = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "torch", "pyarrow", "matplotlib", "PyYAML"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    reg = json.loads((OUT / "registration.json").read_text())
    man = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment": "unified_spatial_benchmark_experiment9", "task_version": "actions15_360current_v1",
        "git_head": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_note": "experiment-9 files are untracked (not committed); hashes below identify them",
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "packages": pk,
        "process_isolation": "one model family per process; torch never shares a process with xgboost / sklearn.ensemble",
        "registration": reg,
        "configs": {p: sha(ROOT / p) for p in ("configs/unified_spatial_benchmark_experiment9_v1.yaml",
                                               "configs/spatial_features_experiment8_v1.yaml",
                                               "configs/actions15_360current_v1.yaml")},
        "feature_table_sha256": sha(ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet"),
        "canonical_manifest_sha256": sha(ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"),
        "reused_artifacts": json.loads((OUT / "tables/reuse_verification.json").read_text()),
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "seeds": {"config_seed": 20261209, "stopping_subset_base": 20261123, "bootstrap": 7, "permutation_importance": 11,
                  "pitch_figure_sample": 13, "audit_reference_bootstrap": 2028},
        "n_checkpoints": len(ckpts), "checkpoints": ckpts,
        "result_files_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted([*OUT.glob("*.csv"), *OUT.glob("tables/*")])},
        "commands": "see CONTINUATION.md and experimental_protocol.md",
    }
    (OUT / "reproducibility_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(f"manifest: {len(ckpts)} checkpoints, {len(code)} code files")


if __name__ == "__main__":
    main()
