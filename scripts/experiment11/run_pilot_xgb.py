"""Experiment 11 pilot worker (XGBoost; never imports torch).

Same procedure as experiment 8 / 10 run_xgb_fold (theta_A, lock-step inner curve over the 4 leave-one-inner-fold-
out splits, rounds = argmin of the pooled inner curve, refit on all outer-training rows) with optional
class weights (configs/experiment11_pilot_v1.yaml):
  * every training partition (each inner-training set, the outer-training set) gets its OWN weights
    w_c = (N/(K n_c))^gamma computed from ITS labels, rescaled to mean 1 over its rows;
  * the inner-held rows carry the weights of their inner-training partition, rescaled to mean 1 over the held
    rows, so the pooled curve is the weighted inner NLL (the arm's training objective);
  * arm base passes no weights at all and must reproduce the stored experiment-10 fold bitwise (--gate).
Writes data/interim/experiment11/pilot/XGB/<arm>/<config>/fold<k>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.sequence_models.splits import LeakageError  # noqa: E402

CFG = ROOT / "configs/experiment11_pilot_v1.yaml"
CFG8 = ROOT / "configs/spatial_features_experiment8_v1.yaml"
OUT = ROOT / "data/interim/experiment11/pilot/XGB"
STORED = {"H5+S+T": ROOT / "data/interim/temporal_experiment10/checkpoints/primary/XGB/H5_S_T"}
LOGF = [None]
K = 15


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    if LOGF[0]:
        with open(LOGF[0], "a") as fh:
            fh.write(line + "\n")


def weights_for(y, gamma):
    n_c = np.bincount(y, minlength=K).astype(float)
    w = (len(y) / (K * n_c)) ** gamma
    return w * len(y) / w[y].sum()


def main():
    import xgboost as xgb
    from src.spatial_experiment8 import models as M
    from src.spatial_experiment8.registry import columns_of
    from src.temporal_experiment10 import data as D
    from src.temporal_experiment10 import features as TF
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--configs", nargs="+", default=["H5+S+T"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()
    if "torch" in sys.modules:
        raise RuntimeError("xgboost worker must not load torch")
    pcfg = yaml.safe_load(CFG.read_text())
    a = pcfg["arms"][args.arm]
    gamma = a.get("class_weight_gamma")
    if set(a) - {"loss", "class_weight_gamma"} or a.get("loss") != "nll":
        raise SystemExit(f"arm {args.arm} is not defined for XGB in the pilot")
    cfg8 = yaml.safe_load(CFG8.read_text())
    xc = cfg8["xgboost"]
    if xgb.__version__ != xc["version"]:
        raise RuntimeError("xgboost version differs from the registered version")
    (ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/logs").mkdir(parents=True, exist_ok=True)
    LOGF[0] = ROOT / f"results/experiment11_audit_behaviour_imbalance_2026-12-28/logs/pilot_xgb_{args.arm}_{datetime.now():%Y%m%d_%H%M%S}.log"
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    y, mid = canon.y, canon.match
    for config in args.configs:
        if config != "H5+S+T":
            raise SystemExit("XGB pilot is registered for H5+S+T only")
        cols = columns_of(["S-GEO"]) + TF.temporal_columns(5, "B", ("T-CLOCK", "T-GAP"))
        X = M.xgb_design(canon.history_ids(5), feats[cols].to_numpy(np.float64))
        for k in args.folds:
            d = OUT / ("_gate" if args.gate else args.arm) / config.replace("+", "_") / f"fold{k}"
            if (d / "meta.json").exists():
                log(f"skip {d}")
                continue
            t0 = time.perf_counter()
            f = next(g for g in folds if g.fold_id == k)
            outer_val = set(f.validation_match_ids)
            inner_folds = [g for g in folds if g.fold_id != k]
            inner = []
            for held in inner_folds:
                tr_ids = [m for g in inner_folds if g is not held for m in g.validation_match_ids]
                if (set(tr_ids) | set(held.validation_match_ids)) & outer_val:
                    raise LeakageError("outer-validation match in an inner set")
                ta, tb = np.isin(mid, tr_ids), np.isin(mid, list(held.validation_match_ids))
                if gamma is None:
                    inner.append((xgb.DMatrix(X[ta], label=y[ta], nthread=xc["nthread"]),
                                  xgb.DMatrix(X[tb], label=y[tb], nthread=xc["nthread"]), int(tb.sum())))
                else:
                    wa = weights_for(y[ta], gamma)
                    wb = wa[y[tb]]
                    wb = wb * len(wb) / wb.sum()
                    inner.append((xgb.DMatrix(X[ta], label=y[ta], weight=wa[y[ta]], nthread=xc["nthread"]),
                                  xgb.DMatrix(X[tb], label=y[tb], weight=wb, nthread=xc["nthread"]), int(tb.sum())))
            params = M.xgb_params(xc["fixed"], xc["primary_candidate"], xc["nthread"], xc["seed"])
            curve = M.lockstep_curve(params, inner, int(xc["max_rounds"]), int(xc["patience"]), log=log, every=100,
                                     min_delta=float(xc.get("min_delta", 0.0)))
            del inner
            r = int(np.argmin(curve)) + 1
            tr, va = np.isin(mid, list(f.train_match_ids)), np.isin(mid, list(f.validation_match_ids))
            if set(np.unique(mid[tr])) & outer_val:
                raise LeakageError("outer-validation match in the outer training set")
            wtr = None if gamma is None else weights_for(y[tr], gamma)
            dtr = xgb.DMatrix(X[tr], label=y[tr], nthread=xc["nthread"]) if gamma is None else \
                xgb.DMatrix(X[tr], label=y[tr], weight=wtr[y[tr]], nthread=xc["nthread"])
            booster = xgb.train(params, dtr, r)
            p = M.xgb_predict_proba(booster, X[va])
            ptr = M.xgb_predict_proba(booster, X[tr])
            fit_nll = float(-np.log(ptr[np.arange(tr.sum()), y[tr]]).mean())
            meta = {"experiment": "experiment11_pilot_v1", "family": "XGB", "arm": args.arm, "configuration": config,
                    "fold": k, "class_weight_gamma": gamma, "class_weights_outer": None if wtr is None else wtr.tolist(),
                    "n_estimators": r, "curve": [round(float(v), 8) for v in curve], "train_rows": int(tr.sum()),
                    "validation_rows": int(va.sum()), "outer_train_nll_unweighted": fit_nll,
                    "seconds": time.perf_counter() - t0, "config_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest()}
            if args.gate:
                stored = np.load(STORED[config] / f"fold{k}" / "proba.npy")
                meta["gate_equals_stored_bitwise"] = bool(np.array_equal(p, stored))
                meta["gate_max_abs_diff"] = float(np.abs(p - stored).max())
                log(f"  gate: bitwise={meta['gate_equals_stored_bitwise']} max|d|={meta['gate_max_abs_diff']:.3g}")
            meta["proba_sha256"] = hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
            meta["complete"] = True
            tmp = d.with_name(d.name + ".tmp")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "proba.npy", p)
            np.save(tmp / "row_id.npy", np.flatnonzero(va))
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
            os.replace(tmp, d)
            log(f"done {args.arm}|{config}|fold{k}: rounds {r} in {meta['seconds']:.0f}s")


if __name__ == "__main__":
    main()
