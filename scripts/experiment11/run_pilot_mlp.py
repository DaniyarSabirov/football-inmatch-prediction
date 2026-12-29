"""Experiment 11 pilot worker (MLP family; torch only, never imports xgboost).

Usage:
  E9_TORCH_THREADS=1 python scripts/experiment11/run_pilot_mlp.py --arm base --configs H5 --folds 0 [--gate]
Writes data/interim/experiment11/pilot/MLP/<arm>/<config>/fold<k>/{proba.npy,row_id.npy,meta.json}
(an existing complete checkpoint is never overwritten). Registered plan: configs/experiment11_pilot_v1.yaml.

--gate (arm base, non-FLAT configs): train through BOTH the unchanged experiment-9 fold_neural and this module's
train_arm, and require both to equal the stored experiment-9/10 OOF probabilities of that fold bitwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("E9_TORCH_THREADS", "1")

from src.experiment11 import pilot_neural as PN  # noqa: E402
from src.sequence_models.splits import LeakageError  # noqa: E402

CFG = ROOT / "configs/experiment11_pilot_v1.yaml"
CFG9 = ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml"
OUT = ROOT / "data/interim/experiment11/pilot/MLP"
LOGDIR = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/logs"
STORED = {"H1": ROOT / "data/interim/unified_spatial_experiment9/checkpoints/primary/MLP/H1",
          "H5": ROOT / "data/interim/unified_spatial_experiment9/checkpoints/primary/MLP/H5",
          "H5+S+T": ROOT / "data/interim/temporal_experiment10/checkpoints/primary/MLP/H5_S_T"}
LOG = [None]


def log(msg: str) -> None:
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    if LOG[0]:
        with open(LOG[0], "a") as fh:
            fh.write(line + "\n")


@dataclass
class FC:                     # what experiment 9's fold_neural reads
    name: str
    window: int
    spatial_columns: list = field(default_factory=list)


def config_spec(name: str):
    """(window, columns, seed_name, flat blocks or None, target)."""
    from src.spatial_experiment8.registry import columns_of
    from src.temporal_experiment10 import features as TF
    sgeo = columns_of(["S-GEO"])
    t5 = TF.temporal_columns(5, "B", ("T-CLOCK", "T-GAP"))
    if name == "H1":
        return 1, [], "H1", None, "next"
    if name == "H5":
        return 5, [], "H5", None, "next"
    if name == "H5+S+T":
        return 5, sgeo + t5, "H5+S-GEO", None, "next"
    reg = yaml.safe_load(CFG.read_text())["feature_configurations"][name]
    blocks = reg["blocks"]
    cols = (sgeo if "S-GEO" in blocks else []) + (t5 if "T5" in blocks else [])
    return 0, cols, name, blocks, reg.get("target", "next")


def ckpt(arm, config, k) -> Path:
    return OUT / arm / config.replace("+", "_").replace(":", "-") / f"fold{k}"


def flat_onehot(canon, blocks) -> np.ndarray:
    H5 = canon.history_ids(5)                          # columns e_{t-4} .. e_t, <START> = 15
    parts = []
    if "lags1-4" in blocks:
        for j in range(4):
            parts.append(np.eye(16, dtype=np.float32)[H5[:, j]])
    if "e_t" in blocks:
        parts.append(np.eye(15, dtype=np.float32)[H5[:, 4]])
    return np.hstack(parts) if parts else np.zeros((len(H5), 0), np.float32)


def run(arm: str, config: str, k: int, canon, feats, folds, cfg9, pcfg, gate: bool) -> dict:
    import torch
    from src.spatial_experiment8.models import SpatialPreprocessor
    from src.unified_spatial_experiment9 import common as C
    from src.unified_spatial_experiment9 import models_neural as NN
    import importlib
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    torch.set_num_threads(int(os.environ["E9_TORCH_THREADS"]))
    torch.use_deterministic_algorithms(True)
    a = dict(pcfg["arms"][arm])
    tcfg = dict(cfg9["families"]["neural_training"])
    cand = dict(cfg9["families"]["MLP"]["candidate"])
    if "weight_decay" in a:
        cand_train = {**cand, "weight_decay": float(a["weight_decay"])}
    else:
        cand_train = cand
    window, cols, seed_name, blocks, target = config_spec(config)
    f = next(g for g in folds if g.fold_id == k)
    mid = canon.match
    y_next = canon.y
    y = canon.manifest["current_class_id"].to_numpy() if target == "current" else y_next
    va = canon.fold == k
    tr = np.isin(mid, list(f.train_match_ids))
    fit_m, stop_m = C.stopping_matches(f.train_match_ids, f.fold_id, float(tcfg["stopping_fraction"]))
    if (set(stop_m) | set(fit_m)) & set(f.validation_match_ids):
        raise LeakageError("stopping / fit matches overlap the outer validation fold")
    if "train_match_fraction" in a:
        frac = float(a["train_match_fraction"])
        rng = np.random.default_rng(C.derive_seed(*pcfg["seeds"]["match_subsample"], k, int(round(frac * 100))))
        fit_m = sorted(int(m) for m in rng.choice(sorted(fit_m), int(round(frac * len(fit_m))), replace=False))
        tr = np.isin(mid, fit_m + list(stop_m))
    fit, stop = np.isin(mid, fit_m), np.isin(mid, stop_m)
    if (fit & va).any() or (stop & va).any() or (fit & stop).any():
        raise LeakageError("row partitions overlap")
    seed = C.derive_seed(tcfg["seed"], f.fold_id, 0, int(hashlib.sha256(f"MLP|{seed_name}".encode()).hexdigest()[:8], 16),
                         int(hashlib.sha256(json.dumps(cand, sort_keys=True).encode()).hexdigest()[:8], 16))
    meta = {"experiment": "experiment11_pilot_v1", "family": "MLP", "arm": arm, "arm_spec": a, "configuration": config,
            "fold": k, "window": window, "columns": cols, "flat_blocks": blocks, "target": target, "seed": seed,
            "seed_name": seed_name, "candidate": cand_train, "fit_matches": len(fit_m), "stop_matches": len(stop_m),
            "config_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest()}

    # ---------------------------------------------------------------- gate: unchanged experiment-9 path
    if gate:
        if blocks is not None or arm != "base":
            raise SystemExit("--gate is defined for arm base on H1 / H5 / H5+S+T only")
        res9 = w9.fold_neural("MLP", canon, feats, FC(seed_name, window, cols), f, folds, cfg9, tr, va, 0, cand, False, None)
        (_, (p9, m9, _)), = res9.items()
        stored = np.load(STORED[config] / f"fold{k}" / "proba.npy")
        meta["gate_exp9_path_equals_stored_bitwise"] = bool(np.array_equal(p9, stored))
        meta["gate_exp9_path_max_abs_diff"] = float(np.abs(p9 - stored).max())
        log(f"  gate: exp9 path vs stored: bitwise={meta['gate_exp9_path_equals_stored_bitwise']} "
            f"max|d|={meta['gate_exp9_path_max_abs_diff']:.3g}")

    # ---------------------------------------------------------------- design
    S = feats[cols].to_numpy(np.float64) if cols else np.zeros((len(y), 0))
    pre = SpatialPreprocessor(cols).fit(S[tr]) if cols else None
    OH = flat_onehot(canon, blocks) if blocks is not None else None
    Hids = canon.history_ids(window) if window else None

    def rows(m):
        Zm = (pre.transform(S[m]) if pre else np.zeros((int(m.sum()), 0))).astype(np.float32)
        if OH is not None:
            Zm = np.hstack([OH[m], Zm])
            A = torch.zeros((int(m.sum()), 0), dtype=torch.int64)
        else:
            A = NN.model_inputs("MLP", Hids[m])
        return A, torch.from_numpy(np.ascontiguousarray(Zm)), torch.from_numpy(y[m])

    # undersampling: fixed draw of fit rows, keep probability rho_c
    keep = fit.copy()
    rho = None
    if "undersample_keep" in a:
        w05 = PN.class_weights(y[fit], 0.5)
        rho = np.minimum(1.0, w05)
        rng = np.random.default_rng(C.derive_seed(*pcfg["seeds"]["undersample"], k))
        u = rng.random(len(y))
        keep = fit & (u < rho[y])
        meta.update(undersample_rho=rho.tolist(), fit_rows_before_undersampling=int(fit.sum()))
    A_f, Z_f, Y_f = rows(keep)
    A_s, Z_s, Y_s = rows(stop)
    class_w, wvec = None, None
    if "class_weight_gamma" in a:
        wvec = PN.class_weights(y[fit], float(a["class_weight_gamma"]))
        class_w = torch.tensor(wvec, dtype=torch.float32)
    if rho is not None:                       # stopping metric consistent with the undersampled objective
        class_w_stop = torch.tensor(rho / (rho[y[fit]].mean()), dtype=torch.float32)
    else:
        class_w_stop = class_w
    focal = float(a["focal_gamma"]) if a.get("loss") == "focal" else None
    d_in = int(Z_f.shape[1])
    if class_w_stop is not None and class_w is None:
        # undersampling: unweighted training loss on the thinned rows; weighted (rho) stopping metric
        res = _train_mixed(PN, window, d_in, cand_train, tcfg, seed, A_f, Z_f, Y_f, A_s, Z_s, Y_s, class_w_stop)
    else:
        res = PN.train_arm("MLP", window, d_in, cand_train, tcfg, seed, A_f, Z_f, Y_f, A_s, Z_s, Y_s,
                           class_w=class_w, focal_gamma=focal)
    A_v, Z_v, Y_v = rows(va)
    p = NN.predict_proba(res["model"], A_v, Z_v)
    if gate:
        stored = np.load(STORED[config] / f"fold{k}" / "proba.npy")
        meta["gate_pilot_path_equals_stored_bitwise"] = bool(np.array_equal(p, stored))
        meta["gate_pilot_path_max_abs_diff"] = float(np.abs(p - stored).max())
        log(f"  gate: pilot path vs stored: bitwise={meta['gate_pilot_path_equals_stored_bitwise']} "
            f"max|d|={meta['gate_pilot_path_max_abs_diff']:.3g}")
    meta.update({"class_weights": None if wvec is None else wvec.tolist(), "focal_gamma": focal,
                 "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"], "stop_reason": res["stop_reason"],
                 "best_stop_metric": res["best_stop_metric"], "fit_nll_unweighted": res["fit_nll_unweighted"],
                 "stop_nll_unweighted": res["stop_nll_unweighted"], "history": res["history"],
                 "fit_rows": int(keep.sum()), "stop_rows": int(stop.sum()), "validation_rows": int(va.sum()),
                 "d_input": d_in, "train_seconds": res["seconds"], "torch_threads": torch.get_num_threads()})
    return p, np.flatnonzero(va), meta


def _train_mixed(PN, window, d, cand, tcfg, seed, A_f, Z_f, Y_f, A_s, Z_s, Y_s, w_stop):
    """Unweighted CE on the (undersampled) fit rows, early stopping on the rho-weighted stopping NLL."""
    import torch
    orig = PN.stop_metric

    def sm(model, a, z, yy, class_w=None, focal_gamma=None):
        return orig(model, a, z, yy, w_stop, None)
    PN.stop_metric = sm
    try:
        return PN.train_arm("MLP", window, d, cand, tcfg, seed, A_f, Z_f, Y_f, A_s, Z_s, Y_s)
    finally:
        PN.stop_metric = orig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()
    if "xgboost" in sys.modules:
        raise RuntimeError("torch worker must not load xgboost")
    pcfg = yaml.safe_load(CFG.read_text())
    if args.arm not in pcfg["arms"]:
        raise SystemExit(f"unregistered arm {args.arm}")
    cfg9 = yaml.safe_load(CFG9.read_text())
    LOGDIR.mkdir(parents=True, exist_ok=True)
    LOG[0] = LOGDIR / f"pilot_mlp_{args.arm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
    from src.temporal_experiment10 import data as D
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    for config in args.configs:
        for k in args.folds:
            d = ckpt(args.arm, config, k) if not args.gate else OUT / "_gate" / config.replace("+", "_") / f"fold{k}"
            if (d / "meta.json").exists():
                log(f"skip {args.arm}|{config}|fold{k}: exists")
                continue
            t0 = time.perf_counter()
            log(f"=== {args.arm}|{config}|fold{k}{' (gate)' if args.gate else ''}")
            p, rid, meta = run(args.arm, config, k, canon, feats, folds, cfg9, pcfg, args.gate)
            if not np.isfinite(p).all() or np.abs(p.sum(1) - 1).max() > 1e-9:
                raise RuntimeError("invalid probabilities")
            meta["seconds"] = time.perf_counter() - t0
            meta["finished"] = datetime.now().isoformat(timespec="seconds")
            meta["proba_sha256"] = hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
            meta["complete"] = True
            tmp = d.with_name(d.name + ".tmp")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "proba.npy", p)
            np.save(tmp / "row_id.npy", rid)
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
            os.replace(tmp, d)
            log(f"done {args.arm}|{config}|fold{k} in {meta['seconds']:.0f}s best_epoch={meta['best_epoch']} "
                f"stop={meta['best_stop_metric']:.5f}")


if __name__ == "__main__":
    main()
