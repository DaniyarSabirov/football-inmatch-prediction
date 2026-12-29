"""Errata E1 (docs/errata_2026-12-28.md): recompute the unified-benchmark evaluation with the corrected percentile
interval and significance flag, WITHOUT touching the historical results.

The unchanged `scripts/unified_benchmark/evaluate_all.py` is run in-process with two redirections only:
  * OUT_DIR -> results/experiment11_audit_behaviour_imbalance_2026-12-28/errata_recompute/unified_benchmark/
  * progress updates (results/unified_benchmark_audit_2026-12-07/progress.json) disabled;
the manifest is still read from its historical location. Then every output file is compared with the historical
file: rows / cells that differ are listed in diff_report.csv. Expected: only the CI endpoints and flags of
comparisons whose replicates contain -inf change.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OLD = ROOT / "results/unified_benchmark_audit_2026-12-07"
NEW = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/errata_recompute/unified_benchmark"


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / "tables").mkdir(exist_ok=True)
    ea = importlib.import_module("scripts.unified_benchmark.evaluate_all")

    class _NoProgress:
        @staticmethod
        def update(*a, **k):
            return None
    ea.P = _NoProgress
    ea.OUT_DIR = NEW
    ea.load_manifest = lambda: pd.read_parquet(OLD / "canonical_evaluation_manifest.parquet")
    ea.main()

    diffs = []
    for new_f in sorted(NEW.rglob("*.csv")):
        rel = new_f.relative_to(NEW)
        old_f = OLD / rel
        if not old_f.exists():
            diffs.append({"file": str(rel), "status": "no historical counterpart"})
            continue
        a, b = pd.read_csv(old_f), pd.read_csv(new_f)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            diffs.append({"file": str(rel), "status": f"shape/columns differ {a.shape} vs {b.shape}"})
            continue
        changed = []
        for c in a.columns:
            x, y = a[c], b[c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                same = (x == y) | (x.isna() & y.isna()) | (np.isclose(x.astype(float), y.astype(float), rtol=0, atol=1e-12))
            else:
                same = (x.astype(str) == y.astype(str))
            for i in np.flatnonzero(~same.to_numpy()):
                changed.append((i, c, x.iloc[i], y.iloc[i]))
        if not changed:
            diffs.append({"file": str(rel), "status": "identical"})
        for i, c, x, y in changed:
            row = b.iloc[i]
            diffs.append({"file": str(rel), "status": "changed", "row": int(i), "column": c, "historical": x, "corrected": y,
                          "model": row.get("model"), "reference": row.get("reference"), "metric": row.get("metric")})
    d = pd.DataFrame(diffs)
    d.to_csv(NEW.parent / "diff_report.csv", index=False)
    print(d[d.status != "identical"].to_string())
    print(json.dumps(d["status"].value_counts().to_dict()))


if __name__ == "__main__":
    main()
