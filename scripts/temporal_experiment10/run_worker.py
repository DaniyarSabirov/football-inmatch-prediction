"""Experiment 10 training worker: ONE model family per process (native-runtime isolation), resumable per
(arm, family, configuration, outer fold [, replicate]).

The fold procedures are imported UNCHANGED:
  XGB / MLR : experiment 8 ``run_xgb_fold`` / ``run_mlr_fold`` (scripts/spatial_experiment8/run_training.py)
  MLP / LSTM: experiment 9 ``fold_neural`` (scripts/unified_spatial_experiment9/run_worker.py)
  T-MARKOV  : experiment 9 ``SpatialMarkov`` + ``select_by_inner_cv``/``inner_splits`` (alpha grid and minimum
              count of the experiment-9 SMARKOV registration), with the registered temporal state q_t:
              H1: q = t_in_stoppage (2 levels); H2/H5: q = bin(Delta tau_{t,1}) in {0}, (0,1], (1,3], (3,10], >10 s,
              plus a sixth level for an UNDEFINED lag-1 gap (START at lag 1; missing is never merged with zero).
Temporal columns are appended to the model's continuous input block (XGB: raw values, NaN = missing; MLR and
neural: experiment 8's SpatialPreprocessor, fitted on the training rows). With an empty temporal block the worker
reproduces the stored baselines (reproduction gate).

Arms: reproduction (fold-0 baseline re-runs), primary (registered cells), smoke (row subsets; never results).
Stored per task: proba.npy, row_id.npy, meta.json (+ the small MLR coefficient file); no XGBoost / torch states.

Usage:
  python -u scripts/temporal_experiment10/run_worker.py --family XGB --arm primary --configs H5+T H5+S+T --folds 0 1 2 3 4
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.sequence_models.splits import LeakageError  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.temporal_experiment10 import features as TF  # noqa: E402
from src.temporal_experiment10 import progress as P  # noqa: E402

REG = ROOT / "configs/temporal_features_experiment10_v1.yaml"
CFG8 = ROOT / "configs/spatial_features_experiment8_v1.yaml"
CFG9 = ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml"
CKPT = D.ART_DIR / "checkpoints"
LOG: Path | None = None
K = 15


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ configurations
@dataclass
class Cell:
    """A feature configuration of experiment 10 (duck-typed for experiment 9's ``design``/``fold_neural``)."""
    name: str                       # registered name, e.g. H5+S+T (used for directories)
    window: int
    spatial: tuple[str, ...]
    temporal_groups: tuple[str, ...] = ()
    design: str = "B"
    seed_name: str = ""             # name entering the neural seed derivation (= base configuration name)
    temporal_cols: list[str] = field(default_factory=list)

    @property
    def spatial_columns(self) -> list[str]:          # used by experiment 9's design(): spatial + temporal block
        from src.spatial_experiment8.registry import columns_of
        sp = columns_of(list(self.spatial)) if self.spatial else []
        return sp + list(self.temporal_cols)

    @property
    def base_name(self) -> str:
        parts = [f"H{self.window}"] + (["S-GEO"] if self.spatial else [])
        return "+".join(parts)


def cell_table(reg: dict) -> dict[str, Cell]:
    out = {}
    for name, spec in reg["configurations"].items():
        groups = tuple(spec["temporal"])
        c = Cell(name, int(spec["window"]), tuple(spec["spatial"]), groups, spec["design"])
        c.temporal_cols = TF.temporal_columns(c.window, c.design, groups)
        c.seed_name = c.base_name
        out[name] = c
    for w in (1, 2, 5):                                   # baselines (reproduction gate / no temporal block)
        for sp in ((), ("S-GEO",)):
            c = Cell(f"H{w}" + ("+S-GEO" if sp else ""), w, sp)
            c.seed_name = c.name
            out[c.name] = c
    return out


# ------------------------------------------------------------------------------------------ guards
def assert_isolation(family: str) -> dict:
    mods = sys.modules
    if family in ("MLP", "LSTM") and "xgboost" in mods:
        raise RuntimeError("torch worker must not load xgboost")
    if family not in ("MLP", "LSTM") and "torch" in mods:
        raise RuntimeError("non-torch worker has loaded torch (duplicate OpenMP runtime hazard)")
    if family == "MLR" and "xgboost" in mods:
        raise RuntimeError("MLR worker has loaded xgboost")
    return {"family": family, "torch_loaded": "torch" in mods, "xgboost_loaded": "xgboost" in mods}


def disk_guard(min_gib: float) -> float:
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < min_gib:
        raise SystemExit(f"free disk {free:.1f} GiB below the registered threshold {min_gib} GiB; stopping")
    return free


def peak_rss_mib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # bytes on macOS


# ------------------------------------------------------------------------------------------ checkpoints
def ckpt_dir(arm: str, family: str, name: str, fold: int, replicate: int = 0) -> Path:
    fam = family + (f"__seed{replicate}" if replicate else "")
    return CKPT / arm / fam / name.replace("+", "_").replace("^", "").replace("(", "").replace(")", "") / f"fold{fold}"


def is_complete(d: Path, n_val: int | None) -> bool:
    from src.unified_spatial_experiment9.common import is_complete as ic
    return ic(d, n_val)


def write_ckpt(d: Path, proba, row_id, meta, extra) -> None:
    from src.unified_spatial_experiment9.common import write_ckpt as wc
    wc(d, proba, row_id, meta, extra)


# ------------------------------------------------------------------------------------------ fold runners
GAP_BIN_EDGES = (0.0, 1.0, 3.0, 10.0)          # registered T-MARKOV bins: {0}, (0,1], (1,3], (3,10], >10 s


def tmarkov_state(window: int, temp) -> tuple[np.ndarray, int, str]:
    """Registered T-MARKOV state q_t (exploratory). Uses only columns of the frozen temporal table."""
    if window == 1:
        q = temp["t_in_stoppage"].to_numpy(np.float64)
        if np.isnan(q).any() or not np.isin(q, (0.0, 1.0)).all():
            raise ValueError("t_in_stoppage must be 0/1")
        return q.astype(np.int64), 2, "t_in_stoppage"
    g = temp["t_gap_lag1_s"].to_numpy(np.float64)
    q = np.full(len(g), 5, dtype=np.int64)                  # 5 = undefined gap (START at lag 1)
    ok = ~np.isnan(g)
    if (g[ok] < 0).any():
        raise ValueError("negative gap")
    q[ok] = np.where(g[ok] == 0.0, 0, 1 + np.searchsorted(np.array(GAP_BIN_EDGES[1:]), g[ok], side="left"))
    return q, 6, "bin(t_gap_lag1_s)"


def run_tmarkov(canon, cell, f, folds):
    import importlib
    from src.unified_spatial_experiment9.models_count import SpatialMarkov
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    cfg9 = yaml.safe_load(CFG9.read_text())
    mc = cfg9["families"]["SMARKOV"]
    temp = D.load_temporal_table(canon.manifest)
    q, L, qname = tmarkov_state(cell.window, temp)
    H = canon.history_ids(cell.window)
    y = canon.y
    va = canon.fold == f.fold_id
    tr = np.isin(canon.match, list(f.train_match_ids))

    def fp(alpha, a, b):
        return SpatialMarkov(alpha, mc["min_context_count"], L).fit(H[a], q[a], y[a]).predict_proba(H[b], q[b])
    best, scores = w9.select_by_inner_cv(fp, list(mc["alpha_grid"]), w9.inner_splits(canon, f, folds), y)
    m = SpatialMarkov(best, mc["min_context_count"], L).fit(H[tr], q[tr], y[tr])
    p = m.predict_proba(H[va], q[va])
    lv = m.level_used
    meta = {"selected_alpha": best, "inner_pooled_log_loss": scores, "state": qname, "n_states": L,
            "alpha_grid": list(mc["alpha_grid"]), "min_context_count": mc["min_context_count"],
            "state_counts_validation": {int(k): int((q[va] == k).sum()) for k in range(L)},
            "share_rows_by_level": {int(j): float((lv == j).mean()) for j in np.unique(lv)}}
    return p, va, meta, {}


def run_fold(family, canon, feats, cell, f, folds, reg, smoke, replicate):
    if family == "T-MARKOV":
        if smoke:
            raise SystemExit("T-MARKOV has no smoke mode")
        return run_tmarkov(canon, cell, f, folds)
    cols = cell.spatial_columns
    H = canon.history_ids(cell.window)
    S = feats[cols].to_numpy(np.float64) if cols else np.zeros((len(H), 0))
    if family in ("XGB", "MLR"):
        import importlib
        rt = importlib.import_module("scripts.spatial_experiment8.run_training")
        rt.LOG = LOG
        cfg8 = yaml.safe_load(CFG8.read_text())
        if family == "XGB":
            xc = cfg8["xgboost"]
            proba, va, meta, extra = rt.run_xgb_fold(canon, H, S, f, folds, cfg8, [xc["primary_candidate"]], smoke)
            extra = {}                                             # D-O1: no booster state stored
        else:
            rt.SOLVER.update({"polish": "lbfgs", "gtol32": None, "hessian_float32": False})   # stored-baseline solver
            proba, va, meta, extra = rt.run_mlr_fold(canon, H, S, cols, f, folds, cfg8, [cfg8["mlr"]["C"]], smoke)
            meta["mlr_solver"] = dict(rt.SOLVER)
        return proba, va, meta, extra
    import importlib
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    w9.LOG = LOG
    cfg9 = yaml.safe_load(CFG9.read_text())
    fam = cfg9["families"][family]
    cand = dict(fam["candidate"]) if family == "MLP" else \
        {**fam["lstm"], "head_hidden": fam["head"]["hidden"], "dropout": fam["head"]["dropout"], **fam["optim"]}
    va = canon.fold == f.fold_id
    tr = np.isin(canon.match, list(f.train_match_ids))

    @dataclass
    class _FC:                                                # what experiment 9's fold_neural reads
        name: str
        window: int
        spatial_columns: list

    fc = _FC(cell.seed_name, cell.window, cols)               # seed derived from the BASE name: matched seeds
    rdir = D.ART_DIR / "resume" / family / cell.name.replace("+", "_") / f"fold{f.fold_id}_r{replicate}"
    rdir.mkdir(parents=True, exist_ok=True)
    res = w9.fold_neural(family, canon, feats, fc, f, folds, cfg9, tr, va, replicate, cand, smoke, rdir)
    (variant, (p, meta, _extra)), = res.items()
    meta["variant"] = variant
    if (rdir / "resume.pt").exists():
        (rdir / "resume.pt").unlink()
    return p, va, meta, {}


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["XGB", "MLR", "MLP", "LSTM", "T-MARKOV"])
    ap.add_argument("--arm", required=True, choices=["primary", "reproduction", "smoke"])
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help="rows per fold subset (arm smoke only)")
    args = ap.parse_args()
    if (args.arm == "smoke") != bool(args.smoke):
        raise SystemExit("--smoke N is required for, and only for, --arm smoke")
    if args.family == "XGB":
        import xgboost
        cfg8 = yaml.safe_load(CFG8.read_text())
        if xgboost.__version__ != cfg8["xgboost"]["version"]:
            raise RuntimeError(f"xgboost {xgboost.__version__} != registered {cfg8['xgboost']['version']}")
    runtime = assert_isolation(args.family)
    reg = yaml.safe_load(REG.read_text())
    cells = cell_table(reg)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (D.OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    LOG = D.OUT_DIR / "logs" / f"worker_{args.family}_{args.arm}_{stamp}.log"
    log(f"start family={args.family} arm={args.arm} configs={args.configs} folds={args.folds} pid={os.getpid()} "
        f"runtime={runtime} VECLIB={os.environ.get('VECLIB_MAXIMUM_THREADS')} E9_TORCH_THREADS={os.environ.get('E9_TORCH_THREADS')}")
    min_gib = float(reg["resources"]["min_free_disk_gib"])
    disk_guard(min_gib)
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    for name in args.configs:
        cell = cells[name]
        if args.arm == "reproduction" and cell.temporal_cols:
            raise SystemExit("the reproduction arm runs baseline configurations only")
        if args.arm == "primary" and not cell.temporal_cols:
            raise SystemExit("baselines are not retrained in the primary arm (reused after the reproduction gate)")
        for k in args.folds:
            f = next(g for g in folds if g.fold_id == k)
            n_val = int((canon.fold == k).sum())
            d = ckpt_dir(args.arm, args.family, name, k, args.replicate)
            task = f"{args.arm}|{args.family}|{name}|fold{k}" + (f"|r{args.replicate}" if args.replicate else "")
            if args.arm != "smoke" and is_complete(d, n_val):
                log(f"skip {task}: verified checkpoint exists")
                continue
            free = disk_guard(min_gib)
            if args.arm != "smoke":
                P.update(task, "running", f"pid {os.getpid()}", family=args.family, configuration=name, fold=k)
            log(f"=== {task}: window {cell.window}, spatial {cell.spatial}, temporal {cell.temporal_cols} "
                f"(free disk {free:.1f} GiB)")
            t0 = time.perf_counter()
            try:
                proba, va, meta, extra = run_fold(args.family, canon, feats, cell, f, folds, reg, args.smoke, args.replicate)
            except Exception as exc:
                if args.arm != "smoke":
                    P.update(task, "failed", f"{type(exc).__name__}: {exc}")
                raise
            row_id = canon.manifest["row_id"].to_numpy()[va]
            if proba.shape != (len(row_id), K) or not np.isfinite(proba).all() or (proba < 0).any() \
                    or np.abs(proba.sum(1) - 1).max() > 1e-9:
                raise RuntimeError(f"{task}: invalid probabilities")
            if args.arm != "smoke" and not np.array_equal(np.sort(row_id), np.flatnonzero(canon.fold == k)):
                raise LeakageError(f"{task}: predicted rows are not exactly outer fold {k}")
            tm = json.loads(D.FEATURE_MANIFEST.read_text())
            meta.update({"experiment": "temporal_features_experiment10_v1", "arm": args.arm, "family": args.family,
                         "configuration": name, "fold": k, "replicate": args.replicate, "window": cell.window,
                         "spatial_groups": list(cell.spatial), "temporal_groups": list(cell.temporal_groups),
                         "temporal_columns": cell.temporal_cols, "design": cell.design, "seed_name": cell.seed_name,
                         "seconds": time.perf_counter() - t0, "peak_rss_mib_process": peak_rss_mib(),
                         "runtime": runtime, "pid": os.getpid(), "registration_sha256": sha(REG),
                         "experiment8_config_sha256": sha(CFG8), "experiment9_config_sha256": sha(CFG9),
                         "temporal_table_content_sha256": tm["content_sha256"], "smoke": bool(args.smoke),
                         "finished": datetime.now().isoformat(timespec="seconds"), "n_validation_rows": int(len(row_id))})
            write_ckpt(d, proba, row_id, meta, extra)
            if args.arm != "smoke":
                if not is_complete(d, n_val):
                    raise RuntimeError(f"{task}: checkpoint failed verification after writing")
                P.update(task, "completed", f"{meta['seconds']:.0f}s", seconds=meta["seconds"],
                         peak_rss_mib=meta["peak_rss_mib_process"], checkpoint=str(d.relative_to(ROOT)))
            log(f"done {task} in {time.perf_counter() - t0:.0f}s (peak RSS {peak_rss_mib():.0f} MiB)")
    log("worker finished")


if __name__ == "__main__":
    main()
