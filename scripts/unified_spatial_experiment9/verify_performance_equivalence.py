"""Verifies that the performance amendments of 2026-12-09 (one torch thread per process, row-subset preprocessing,
RF n_jobs) leave results BITWISE unchanged: re-computes completed fold(s) with the amended code path and compares
with the stored checkpoints. Writes results/.../performance/equivalence_<tag>.json.
Usage: E9_TORCH_THREADS=1 python scripts/unified_spatial_experiment9/verify_performance_equivalence.py --neural LSTM H1 0
       python scripts/unified_spatial_experiment9/verify_performance_equivalence.py --rf-njobs
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/unified_spatial_experiment9"))
import numpy as np
OUT = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09/performance"


def neural(kind, config, k):
    import run_worker as W
    from src.unified_spatial_experiment9 import common as C, registry as R
    cfg = R.load_config()
    canon, feats = C.load_inputs()
    fc = R.feature_configurations(cfg)[config]
    f = next(g for g in canon.inputs.folds if g.fold_id == k)
    tr, va = np.isin(canon.match, list(f.train_match_ids)), canon.fold == k
    fam = cfg["families"][kind]
    cand = dict(fam["candidate"]) if kind == "MLP" else {**fam["lstm"], "head_hidden": fam["head"]["hidden"],
                                                         "dropout": fam["head"]["dropout"], **fam["optim"]}
    t0 = time.perf_counter()
    res = W.fold_neural(kind, canon, feats, fc, f, canon.inputs.folds, cfg, tr, va, 0, cand, None, None)
    v = next(iter(res))
    p, meta, _ = res[v]
    d = C.ckpt_dir("primary", v, config, k)
    stored = np.load(d / "proba.npy")
    sm = json.loads((d / "meta.json").read_text())
    out = {"check": f"{v} {config} fold {k}", "torch_threads_now": meta["torch_threads"],
           "torch_threads_stored": sm.get("torch_threads"), "best_epoch_now": meta["best_epoch"], "best_epoch_stored": sm["best_epoch"],
           "max_abs_dp": float(np.abs(p - stored).max()),
           "sha256_now": hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest(), "sha256_stored": sm["proba_sha256"],
           "seconds_now": time.perf_counter() - t0, "seconds_stored": sm["seconds"]}
    out["bitwise_identical"] = out["sha256_now"] == out["sha256_stored"]
    return out, f"{v}_{config}_fold{k}"


def rf_njobs():
    from sklearn.datasets import make_classification
    sys.path.insert(0, str(ROOT))
    from src.unified_spatial_experiment9 import models_rf as RFm
    X, y = make_classification(20000, 40, n_informative=12, n_classes=15, n_clusters_per_class=1, random_state=0)
    X = X.astype(np.float32)
    cand = {"n_estimators": 40, "max_depth": None, "min_samples_leaf": 20, "max_features": "sqrt"}
    r = {}
    for nj in (1, 3, 6):
        t0 = time.perf_counter()
        res = RFm.fit_predict_forest(X[:15000], y[:15000], X[15000:], cand, [11, 12, 13, 14], nj)
        r[nj] = (res, time.perf_counter() - t0)
    out = {"check": "RF n_jobs 1 / 3 / 6 on synthetic data (40 trees, 4 chunks)",
           "max_abs_dp_val_1_vs_3": float(np.abs(r[1][0]["p_val"] - r[3][0]["p_val"]).max()),
           "max_abs_dp_val_6_vs_3": float(np.abs(r[6][0]["p_val"] - r[3][0]["p_val"]).max()),
           "max_abs_dp_oob_6_vs_3": float(np.abs(r[6][0]["p_oob"] - r[3][0]["p_oob"]).max()),
           "seconds": {nj: v[1] for nj, v in r.items()}}
    out["bitwise_identical"] = out["max_abs_dp_val_1_vs_3"] == 0 and out["max_abs_dp_val_6_vs_3"] == 0 and out["max_abs_dp_oob_6_vs_3"] == 0
    return out, "RF_njobs"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", nargs=3)
    ap.add_argument("--rf-njobs", action="store_true")
    a = ap.parse_args()
    out, tag = neural(a.neural[0], a.neural[1], int(a.neural[2])) if a.neural else rf_njobs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"equivalence_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
