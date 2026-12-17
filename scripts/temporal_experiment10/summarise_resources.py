"""Experiment 10: actual runtime, peak memory and disk of the 10A/10B runs (reads checkpoint meta.json only).

Writes results/temporal_features_experiment10_2026-12-15/resources/{fold_tasks.csv, resources_summary.json}.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.temporal_experiment10 import data as D  # noqa: E402

OUT = D.OUT_DIR / "resources"


def du_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for meta in sorted((D.ART_DIR / "checkpoints").glob("*/*/*/fold*/meta.json")):
        m = json.loads(meta.read_text())
        rows.append({"arm": m.get("arm"), "family": m.get("family"), "configuration": m.get("configuration"),
                     "fold": m.get("fold"), "replicate": m.get("replicate"), "smoke": m.get("smoke"),
                     "seconds": m.get("seconds"), "peak_rss_mib": m.get("peak_rss_mib_process"),
                     "finished": m.get("finished"),
                     "checkpoint_bytes": du_bytes(meta.parent)})
    df = pd.DataFrame(rows).sort_values(["arm", "family", "configuration", "fold"])
    df.to_csv(OUT / "fold_tasks.csv", index=False)
    by = df.groupby(["arm", "family", "configuration"]).agg(
        n_folds=("fold", "size"), seconds_total=("seconds", "sum"), seconds_mean=("seconds", "mean"),
        peak_rss_mib_max=("peak_rss_mib", "max"), bytes_total=("checkpoint_bytes", "sum")).reset_index()
    by.to_csv(OUT / "by_cell.csv", index=False)
    usage = shutil.disk_usage(ROOT)
    pilot = df[df.arm == "primary"]
    first = pd.to_datetime(pilot["finished"]).min() - pd.to_timedelta(
        pilot.loc[pd.to_datetime(pilot["finished"]).idxmin(), "seconds"], unit="s")
    summary = {
        "pilot_fold_tasks": int(len(pilot)), "pilot_compute_hours": round(pilot["seconds"].sum() / 3600, 2),
        "pilot_wall_clock_hours": round((pd.to_datetime(pilot["finished"]).max() - first).total_seconds() / 3600, 2),
        "reproduction_compute_hours": round(df[df.arm == "reproduction"]["seconds"].sum() / 3600, 2),
        "peak_rss_mib_any_worker": float(df["peak_rss_mib"].max()),
        "artefact_dir_bytes": du_bytes(D.ART_DIR), "temporal_feature_table_bytes": D.FEATURE_TABLE.stat().st_size,
        "results_dir_bytes": du_bytes(D.OUT_DIR),
        "checkpoint_bytes_per_fold_task_mean": float(df[df.arm != "smoke"]["checkpoint_bytes"].mean()),
        "free_disk_gib_now": round(usage.free / 2**30, 2), "min_free_disk_gib_threshold": 8,
        "machine": subprocess.run(["sysctl", "-n", "hw.model", "hw.memsize", "hw.ncpu"], capture_output=True,
                                  text=True).stdout.split(),
        "max_parallel_workers_used": 2,
    }
    (OUT / "resources_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(by.to_string())
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
