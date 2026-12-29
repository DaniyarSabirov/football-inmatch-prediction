"""Experiment 11, F2: Random Forest on the temporal (H_w+T) and spatio-temporal (H_w+S+T) configurations.

Protocol = experiment 9's RF exactly (`scripts/unified_spatial_experiment9/run_worker.py::fold_rf`, unchanged):
fixed candidate C (200 trees as 4 chunks of 50, min_samples_leaf 20, max_features sqrt, unbounded depth), raw
features with native NaN handling, RF-orig = unsmoothed forest probability, RF-mix = (1 - lambda) p + lambda
pi_Laplace with lambda chosen on out-of-bag rows (training only). Feature block = experiment 10's aligned T_w
(T-CLOCK + gaps of lags 1..w-1), appended to S-GEO for +S+T; identical columns to the MLR / XGB / MLP / LSTM
temporal cells. Seeds derive from the BASE configuration name (H_w or H_w+S-GEO), as in experiment 10, so the
+T forest is seed-matched to its stored experiment-9 baseline.
Output: data/interim/experiment11/f2_rf/{RF-orig,RF-mix}/<config>/fold<k>/{proba.npy,row_id.npy,meta.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/interim/experiment11/f2_rf"


@dataclass
class FC:
    name: str
    window: int
    spatial_columns: list = field(default_factory=list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["H1+T", "H2+T", "H5+T", "H1+S+T", "H2+S+T", "H5+S+T"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    if "torch" in sys.modules or "xgboost" in sys.modules:
        raise RuntimeError("RF worker must not load torch / xgboost")
    from src.spatial_experiment8.registry import columns_of
    from src.temporal_experiment10 import data as D
    from src.temporal_experiment10 import features as TF
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    cfg9 = yaml.safe_load((ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml").read_text())
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    for config in args.configs:
        w = int(config[1])
        has_s = "+S" in config
        cols = (columns_of(["S-GEO"]) if has_s else []) + TF.temporal_columns(w, "B", ("T-CLOCK", "T-GAP"))
        fc = FC(f"H{w}" + ("+S-GEO" if has_s else ""), w, cols)
        for k in args.folds:
            dirs = {v: OUT / v / config.replace("+", "_") / f"fold{k}" for v in ("RF-orig", "RF-mix")}
            if all((d / "meta.json").exists() for d in dirs.values()):
                print(f"skip {config} fold {k}", flush=True)
                continue
            free = shutil.disk_usage(ROOT).free / 2 ** 30
            if free < 4.0:
                raise SystemExit(f"free disk {free:.1f} GiB < 4 GiB: stopping (blocker)")
            t0 = time.perf_counter()
            f = next(g for g in folds if g.fold_id == k)
            va = canon.fold == k
            tr = np.isin(canon.match, list(f.train_match_ids))
            res = w9.fold_rf(canon, feats, fc, f, folds, cfg9, tr, va, False)
            rid = np.flatnonzero(va)
            for variant, (p, meta, _) in res.items():
                d = dirs[variant]
                tmp = d.with_name(d.name + ".tmp")
                tmp.mkdir(parents=True, exist_ok=True)
                from src.experiment11.storage import safe_proba_array
                arr, why = safe_proba_array(p)                    # float32 only if no underflow (errata X3, X8)
                np.save(tmp / "proba.npy", arr)
                np.save(tmp / "row_id.npy", rid)
                meta = {**meta, "experiment": "experiment11_F2_rf_temporal", "configuration": config, "fold": k,
                        "seed_name": fc.name, "temporal_columns": TF.temporal_columns(w, "B", ("T-CLOCK", "T-GAP")),
                        "train_rows": int(tr.sum()), "validation_rows": int(va.sum()),
                        "seconds": time.perf_counter() - t0, "finished": datetime.now().isoformat(timespec="seconds"),
                        "proba_sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(), "storage_dtype": str(arr.dtype), "storage": why,
                        "outer_strict_nll_float64": float(-np.log(p[np.arange(len(rid)), canon.y[rid]]).mean()) if (p[np.arange(len(rid)), canon.y[rid]] > 0).all() else float("inf"),
                        "complete": True}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
                os.replace(tmp, d)
            print(f"done RF {config} fold {k} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
