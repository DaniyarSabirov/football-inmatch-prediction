"""Experiment 11, F1: inner out-of-fold (OOF) predictions for the nested decision-layer study.

For every outer fold v and every inner held fold u != v, a model is trained on the three remaining training folds
with EXACTLY the protocol of the stored outer model, and predicts fold u. The four inner predictions of outer fold v
cover all of v's outer-training rows. Decision-rule parameters for fold v are later selected on these rows only, so
fold v's labels never choose anything (nested). The stored outer OOF predictions (unchanged) are evaluated.

Protocols (identical to the stored cells):
  MARKOV H_w  unified MarkovBackoff, alpha = the outer fold's nested selection (tables/selection/MARKOV_H*.csv), n_min 20
  MLR H_w     unified fast_models.MLR (sklearn newton-cholesky on cells), C = the outer fold's selection (MLR_H*.csv)
  XGB         experiment 8 theta_A, nthread 6, seed 20261208, n_rounds = the outer fold's selected rounds (meta), so each
              inner model equals the lock-step inner booster at that round
  MLP         experiment 9 fold_neural (candidate F, AdamW, early stopping on 10 % of the inner-training matches),
              seed derived from the synthetic fold id 100 + 10 v + u and the stored cell's seed name; replicate r
Output: data/interim/experiment11/f1_inner/<family>/<config>[__seed<r>]/outer<v>/{proba.npy (float32), row_id.npy,
inner_fold.npy, meta.json}. Existing outputs are never overwritten. Disk guard: stop below 4 GiB free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("E11_F1_OUT", ROOT / "data/interim/experiment11/f1_inner"))   # override: reproduction checks
SEL = ROOT / "results/unified_benchmark_audit_2026-12-07/tables/selection"
MIN_FREE_GIB = 4.0


@dataclass
class Fold:
    fold_id: int
    train_match_ids: tuple
    validation_match_ids: tuple


@dataclass
class FC:
    name: str
    window: int
    spatial_columns: list = field(default_factory=list)


def disk_guard():
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < MIN_FREE_GIB:
        raise SystemExit(f"free disk {free:.1f} GiB < {MIN_FREE_GIB} GiB: stopping (blocker)")
    return free


def spec(config):
    from src.spatial_experiment8.registry import columns_of
    from src.temporal_experiment10 import features as TF
    sgeo = columns_of(["S-GEO"])
    t5 = TF.temporal_columns(5, "B", ("T-CLOCK", "T-GAP"))
    return {"H1": (1, [], "H1"), "H2": (2, [], "H2"), "H5": (5, [], "H5"), "H5+S-GEO": (5, sgeo, "H5+S-GEO"),
            "H5+S+T": (5, sgeo + t5, "H5+S-GEO")}[config]


def stored_rounds(config, v):
    d = ROOT / ("data/interim/temporal_experiment10/checkpoints/primary/XGB/H5_S_T" if config == "H5+S+T"
                else f"data/interim/spatial_features_experiment8/checkpoints/primary/XGB/{config.replace('+', '_')}")
    return int(json.loads((d / f"fold{v}/meta.json").read_text())["n_estimators"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["MARKOV", "MLR", "XGB", "MLP"])
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--outer", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    if args.family == "MLP":
        os.environ.setdefault("E9_TORCH_THREADS", "1")
    from src.temporal_experiment10 import data as D
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    y, mid = canon.y, canon.match
    for config in args.configs:
        window, cols, seed_name = spec(config)
        name = config.replace("+", "_") + (f"__seed{args.replicate}" if args.replicate else "")
        for v in args.outer:
            d = OUT / args.family / name / f"outer{v}"
            if (d / "meta.json").exists():
                print(f"skip {d}", flush=True)
                continue
            disk_guard()
            t0 = time.perf_counter()
            fv = next(g for g in folds if g.fold_id == v)
            inner = [g for g in folds if g.fold_id != v]
            P_parts, P_parts_f64, rows, ufold, sub = [], [], [], [], []
            for held in inner:
                tr_ids = [m for g in inner if g is not held for m in g.validation_match_ids]
                if set(tr_ids) & set(fv.validation_match_ids) or set(held.validation_match_ids) & set(fv.validation_match_ids):
                    raise RuntimeError("outer-validation match in an inner set")
                a, b = np.isin(mid, tr_ids), np.isin(mid, list(held.validation_match_ids))
                t1 = time.perf_counter()
                if args.family == "MARKOV":
                    from src.unified_benchmark.fast_models import MarkovBackoff
                    alpha = float(pd.read_csv(SEL / f"MARKOV_{config}.csv").set_index("fold_id").at[v, "chosen"])
                    H = canon.history_ids(window)
                    p = MarkovBackoff(alpha, 20, True).fit(H[a], y[a]).predict_proba(H[b])
                    info = {"alpha": alpha}
                elif args.family == "MLR":
                    from src.unified_benchmark.fast_models import MLR
                    Cv = float(pd.read_csv(SEL / f"MLR_{config}.csv").set_index("fold_id").at[v, "chosen"])
                    H = canon.history_ids(window)
                    m = MLR(Cv).fit(H[a], y[a])
                    p = m.predict_proba(H[b])
                    info = {"C": Cv}
                elif args.family == "XGB":
                    import xgboost as xgb
                    from src.spatial_experiment8 import models as M
                    cfg8 = yaml.safe_load((ROOT / "configs/spatial_features_experiment8_v1.yaml").read_text())
                    xc = cfg8["xgboost"]
                    X = M.xgb_design(canon.history_ids(window), feats[cols].to_numpy(np.float64) if cols else None)
                    r = stored_rounds(config, v)
                    params = M.xgb_params(xc["fixed"], xc["primary_candidate"], xc["nthread"], xc["seed"])
                    bst = xgb.train(params, xgb.DMatrix(X[a], label=y[a], nthread=xc["nthread"]), r)
                    p = M.xgb_predict_proba(bst, X[b])
                    info = {"rounds": r}
                else:
                    import importlib
                    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
                    cfg9 = yaml.safe_load((ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml").read_text())
                    cand = dict(cfg9["families"]["MLP"]["candidate"])
                    fsyn = Fold(100 + 10 * v + held.fold_id, tuple(sorted(tr_ids)), tuple(held.validation_match_ids))
                    res = w9.fold_neural("MLP", canon, feats, FC(seed_name, window, cols), fsyn, folds, cfg9, a, b,
                                         args.replicate, cand, False, None)
                    (_, (p, mm, _)), = res.items()
                    info = {"seed": mm["seed"], "best_epoch": mm["best_epoch"], "fit_rows": mm["fit_rows"], "stop_rows": mm["stop_rows"]}
                if not np.isfinite(p).all() or np.abs(p.sum(1) - 1).max() > 1e-6:
                    raise RuntimeError("invalid inner probabilities")
                P_parts.append(p.astype(np.float32))
                P_parts_f64.append(np.asarray(p, np.float64))
                rows.append(np.flatnonzero(b))
                ufold.append(np.full(int(b.sum()), held.fold_id, np.int8))
                sub.append({"inner_held_fold": held.fold_id, "inner_train_matches": len(tr_ids),
                            "inner_train_rows": int(a.sum()), "inner_held_rows": int(b.sum()),
                            "inner_train_class_counts": np.bincount(y[a], minlength=15).tolist(),
                            "seconds": time.perf_counter() - t1, **info})
                print(f"  {args.family}|{name}|outer{v}|inner{held.fold_id}: {time.perf_counter() - t1:.0f}s", flush=True)
            rid = np.concatenate(rows)
            if not np.array_equal(np.sort(rid), np.flatnonzero(canon.fold != v)):
                raise RuntimeError("inner OOF rows are not exactly the outer-training rows")
            tmp = d.with_name(d.name + ".tmp")
            tmp.mkdir(parents=True, exist_ok=True)
            from src.experiment11.storage import safe_proba_array
            Pv, storage_why = safe_proba_array(np.concatenate([q.astype(np.float64) for q in P_parts_f64]))  # errata X3
            np.save(tmp / "proba.npy", Pv)
            np.save(tmp / "row_id.npy", rid)
            np.save(tmp / "inner_fold.npy", np.concatenate(ufold))
            meta = {"experiment": "experiment11_F1_inner_oof", "family": args.family, "configuration": config,
                    "replicate": args.replicate, "outer_fold": v, "inner": sub, "dtype": str(Pv.dtype), "storage": storage_why,
                    "proba_sha256": hashlib.sha256(np.ascontiguousarray(Pv).tobytes()).hexdigest(),
                    "seconds": time.perf_counter() - t0, "finished": datetime.now().isoformat(timespec="seconds"),
                    "complete": True}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
            os.replace(tmp, d)
            print(f"done {args.family}|{name}|outer{v} in {meta['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
