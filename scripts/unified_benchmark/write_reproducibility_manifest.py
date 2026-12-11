"""Write reproducibility_manifest.json: environment, git state, configs, input/output hashes, commands."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/unified_benchmark_audit_2026-12-07"
ART = ROOT / "data/interim/unified_benchmark_audit"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> None:
    pk = {}
    for n in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "scipy", "pyarrow", "matplotlib", "pyyaml", "pytest"):
        try:
            pk[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pk[n] = None
    files = {}
    for pat in ("predictions/*.parquet", "training/*/fold*.npz", "training/*/fold*.json", "rf_remedies/*.npz", "rf_remedies/*.json", "rf_reselect/*.npz"):
        for p in sorted(ART.glob(pat)):
            files[str(p.relative_to(ROOT))] = sha(p)
    outputs = {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.rglob("*"))
               if p.is_file() and p.suffix in (".csv", ".json", ".parquet", ".md", ".tex", ".bib", ".pdf")
               and "reproducibility_manifest" not in p.name and ".progress" not in p.name and p.name not in ("progress.json", "PROGRESS.md")}
    m = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task_version": "actions15_360current_v1",
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "packages": pk,
        "git": {"head": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "tracked_files_modified": git("diff", "--name-only").splitlines(),
                "untracked_new_files": git("ls-files", "--others", "--exclude-standard").splitlines()},
        "configs": {c: sha(ROOT / c) for c in ("configs/actions15_360current_v1.yaml", "configs/unified_benchmark_audit_v1.yaml",
                                               "configs/mlp_h5_experiment6b_v1.yaml", "configs/lstm_h5_experiment6c_v1.yaml",
                                               "configs/random_forest_h5_experiment7_v1.yaml", "configs/xgboost_experiment5_v1.yaml",
                                               "configs/canonical_baselines_v1.yaml")},
        "seeds": {"neural_and_rf_base": 20261123, "xgboost": 20261120, "bootstrap": 7, "demo_random_shot": 20261207,
                  "convention": "numpy SeedSequence derive_seed(base, outer_fold, held_inner+1 | 0, candidate, replicate) (experiments 6B/6C/7)"},
        "threads": "1 thread per training worker (torch.set_num_threads(1), deterministic algorithms); up to 5 workers",
        "manifest": json.loads((OUT / "canonical_evaluation_manifest_summary.json").read_text()),
        "artefact_sha256": files,
        "output_sha256": outputs,
        "commands_in_order": [
            "python scripts/unified_benchmark/snapshot_repository_state.py results/unified_benchmark_audit_2026-12-07/pre_audit/repository_snapshot_pre_audit.json",
            "python scripts/unified_benchmark/reconcile_dataset.py",
            "python scripts/unified_benchmark/verify_feature_equivalence.py",
            "python scripts/unified_benchmark/verify_generic_trainers.py",
            "python -u scripts/unified_benchmark/run_fast_models.py",
            "python scripts/unified_benchmark/supervise_training.py --detach",
            "python -u scripts/unified_benchmark/rf_remedies.py H5 ; python -u scripts/unified_benchmark/rf_remedies.py H1 H2",
            "python scripts/unified_benchmark/rf_mixture_grid_extension.py H1 H2 H5",
            "python -u scripts/unified_benchmark/rf_reselect.py H1 H2 H5",
            "python scripts/unified_benchmark/rf_reselect_lambda_sensitivity.py",
            "python -u scripts/unified_benchmark/investigate_logistic.py",
            "python -u scripts/unified_benchmark/evaluate_all.py",
            "python scripts/unified_benchmark/calibration_summary.py",
            "python scripts/unified_benchmark/collect_tables.py",
            "python scripts/unified_benchmark/make_figures.py",
            "python scripts/unified_benchmark/latex_tables.py ; (cd results/unified_benchmark_audit_2026-12-07/report && latexmk -xelatex main.tex)",
            "python -u scripts/unified_benchmark/independent_audit.py",
            "python scripts/unified_benchmark/snapshot_repository_state.py results/unified_benchmark_audit_2026-12-07/post_audit/repository_snapshot_post_audit.json  (before independent_audit.py)",
            "python -m pytest -q -p no:cacheprovider",
            "python scripts/unified_benchmark/demo_prediction.py --random-shot > results/unified_benchmark_audit_2026-12-07/study_guide/demo_example_output.txt",
            "python scripts/unified_benchmark/write_reproducibility_manifest.py",
        ],
        "results": {"independent_audit": "audit/independent_audit.csv", "test_suite": "test_results.txt"},
        "final_test": "the 83 final-test matches of results/markov_hmm_pilot/split_manifest.json were never loaded; only their ids are used to assert absence",
    }
    (OUT / "reproducibility_manifest.json").write_text(json.dumps(m, indent=1))
    print(f"{len(files)} artefacts, {len(outputs)} outputs hashed")


if __name__ == "__main__":
    main()
