"""Experiment 8 training worker: one model family per process (runtime isolation, see
runtime_incident_2026-12-08.md), resumable per (arm, family, configuration, outer fold).

For every outer fold k the worker uses ONLY the outer-training matches (the other 4 folds):
- XGBoost: 4 inner boosters (leave-one-inner-fold-out over the 4 training folds) trained in lockstep;
  the pooled inner log-loss curve selects (candidate, rounds); refit on all outer-training rows.
- MLR: the spatial preprocessor and the model are fitted on the outer-training rows (fixed C); in the
  tuning-sensitivity arm C is chosen by the same nested inner CV (preprocessor refitted per inner split).
Predictions are made once for the outer validation fold. A checkpoint directory is written atomically
(temp dir + rename) and is COMPLETE only when meta.json says so and the stored probabilities pass the
shape / row / normalisation checks; incomplete directories are ignored and recomputed.

Usage:
  python -u scripts/spatial_experiment8/run_training.py --family XGB [--arm primary|tuning_sensitivity]
         [--configs H1 H5 ...] [--folds 0 1 2 3 4] [--smoke N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.spatial_experiment8 import progress  # noqa: E402
from src.spatial_experiment8.data import ART_DIR, OUT_DIR, load_canonical, load_feature_table  # noqa: E402
from src.spatial_experiment8 import models as M  # noqa: E402
from src.spatial_experiment8.registry import columns_of  # noqa: E402
from src.sequence_models.splits import LeakageError  # noqa: E402

CONFIG = ROOT / "configs/spatial_features_experiment8_v1.yaml"
CKPT = ART_DIR / "checkpoints"
LOG = None


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def ckpt_dir(arm: str, family: str, config: str, fold: int, smoke: bool) -> Path:
    base = CKPT / ("smoke" if smoke else arm) / family / config.replace("+", "_")
    return base / f"fold{fold}"


def is_complete(d: Path, n_val: int) -> bool:
    meta = d / "meta.json"
    if not meta.exists():
        return False
    m = json.loads(meta.read_text())
    if not m.get("complete"):
        return False
    p = np.load(d / "proba.npy")
    rid = np.load(d / "row_id.npy")
    ok = p.shape == (n_val, M.K) and len(rid) == n_val and np.isfinite(p).all() and (p >= 0).all() \
        and np.abs(p.sum(1) - 1).max() < 1e-9 and hashlib.sha256(p.tobytes()).hexdigest() == m["proba_sha256"]
    return bool(ok)


def write_ckpt(d: Path, proba: np.ndarray, row_id: np.ndarray, meta: dict, extra: dict[str, bytes]) -> None:
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    np.save(tmp / "proba.npy", proba)
    np.save(tmp / "row_id.npy", row_id)
    for name, blob in extra.items():
        (tmp / name).write_bytes(blob)
    meta = {**meta, "proba_sha256": hashlib.sha256(np.ascontiguousarray(proba).tobytes()).hexdigest(), "complete": True}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)


def design_inputs(canon, feats, spec):
    H = canon.history_ids(int(spec["window"]))
    cols = columns_of(spec["groups"]) if spec["groups"] else []
    cols = [spec.get("replace", {}).get(c, c) for c in cols]
    S = feats[cols].to_numpy(np.float64) if cols else np.zeros((len(H), 0))
    return H, S, cols


GROUPS5 = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"]


def exploratory_specs(cfg) -> dict:
    """Exploratory configurations derived from the registered ``exploratory`` section (not part of the
    primary matrix; the registered configuration file is not edited):
    - leave-one-group-out of H5+S-GEO+S-VIS: ``H5+S-GEO+S-VIS-minus-<group>``;
    - goalkeeper sensitivity: ``H1+S-LOCAL-exclGK``, the S-LOCAL opponent columns that have an
      ``*_excl_gk`` variant replaced by it (mean_distance_3_nearest_opponents has none and is kept)."""
    ex = cfg["exploratory"]
    specs = {}
    full = cfg["configurations"][ex["leave_one_group_out_of"]]
    for g in GROUPS5:
        groups = [x for x in GROUPS5 if x != g]
        specs[f"{ex['leave_one_group_out_of']}-minus-{g}"] = {"window": full["window"], "groups": groups}
    if ex.get("goalkeeper_sensitivity"):
        specs["H1+S-LOCAL-exclGK"] = {"window": 1, "groups": ["S-LOCAL"], "replace": {
            c: f"{c}_excl_gk" for c in ("nearest_opponent_distance", "opponents_within_5m",
                                        "opponents_within_10m", "opponents_within_15m")}}
    return specs


# ------------------------------------------------------------------------------------------ XGBoost
def run_xgb_fold(canon, H, S, f, folds, cfg, candidates, smoke_rows):
    import xgboost as xgb
    xc = cfg["xgboost"]
    X = M.xgb_design(H, S)
    y, mid = canon.y, canon.match
    outer_val = set(f.validation_match_ids)
    inner_folds = [g for g in folds if g.fold_id != f.fold_id]

    def rows(match_ids):
        m = np.isin(mid, list(match_ids))
        if smoke_rows:
            idx = np.where(m)[0][::max(1, int(m.sum() // smoke_rows))]
            m = np.zeros_like(m)
            m[idx] = True
        return m

    inner = []
    for held in inner_folds:
        tr_ids = [m for g in inner_folds if g is not held for m in g.validation_match_ids]
        if (set(tr_ids) | set(held.validation_match_ids)) & outer_val:
            raise LeakageError("outer-validation match in an inner set")
        a, b = rows(tr_ids), rows(held.validation_match_ids)
        inner.append((xgb.DMatrix(X[a], label=y[a], nthread=xc["nthread"]),
                      xgb.DMatrix(X[b], label=y[b], nthread=xc["nthread"]), int(b.sum())))
    records, scores = [], []
    for ci, cand in enumerate(candidates):
        t0 = time.perf_counter()
        params = M.xgb_params(xc["fixed"], cand, xc["nthread"], xc["seed"])
        curve = M.lockstep_curve(params, inner, int(xc["max_rounds"]), int(xc["patience"]), log=log, every=100,
                                 min_delta=float(xc.get("min_delta", 0.0)))
        r = int(np.argmin(curve)) + 1
        scores.append((round(float(curve[r - 1]), 12), ci, r))
        records.append({"candidate": ci, **cand, "best_rounds": r, "rounds_trained": len(curve),
                        "inner_log_loss": float(curve[r - 1]), "hit_max_rounds": len(curve) == int(xc["max_rounds"]),
                        "seconds": time.perf_counter() - t0, "curve": [round(float(v), 8) for v in curve]})
        log(f"  cand {ci} -> rounds {r}/{len(curve)} pooled inner LL {curve[r - 1]:.6f} ({time.perf_counter() - t0:.0f}s)")
    del inner
    best, ci, r = min(scores)
    tr, va = rows(f.train_match_ids), np.isin(mid, list(f.validation_match_ids))
    if smoke_rows:
        va = rows(f.validation_match_ids)
    if set(np.unique(mid[tr])) & outer_val:
        raise LeakageError("outer-validation match in the outer training set")
    t0 = time.perf_counter()
    params = M.xgb_params(xc["fixed"], candidates[ci], xc["nthread"], xc["seed"])
    booster = xgb.train(params, xgb.DMatrix(X[tr], label=y[tr], nthread=xc["nthread"]), r)
    proba = M.xgb_predict_proba(booster, X[va])
    meta = {"selected_candidate": ci, **{f"selected_{k}": v for k, v in candidates[ci].items()}, "n_estimators": r,
            "selected_inner_log_loss": best, "candidates": records, "train_rows": int(tr.sum()), "validation_rows": int(va.sum()),
            "n_features": int(X.shape[1]), "refit_seconds": time.perf_counter() - t0,
            "rounds_at_max": r == int(xc["max_rounds"])}
    return proba, va, meta, {"model.ubj": bytes(booster.save_raw("ubj"))}


# ------------------------------------------------------------------------------------------ MLR
# MLR float64 phase (amendment 2026-12-08 21:00; code_changes.md section 5). Default = original solver.
SOLVER = {"polish": "lbfgs", "gtol32": None, "hessian_float32": False}


def other_worker_position(pid: int, order: list[str]) -> int | None:
    """Index in ``order`` of the configuration the worker ``pid`` is running (progress.json), or None."""
    st = json.loads((OUT_DIR / "progress.json").read_text())
    for task, rec in st.get("tasks", {}).items():
        if rec.get("status") == "running" and rec.get("note") == f"started pid {pid}" and rec.get("configuration") in order:
            return order.index(rec["configuration"])
    return None


def fit_mlr(H, S, cols, idx, y, C, mc, init=None):
    pre = M.SpatialPreprocessor(cols).fit(S[idx]) if cols else None
    X = M.mlr_design(H[idx], S[idx], pre)
    m = M.LBFGSMLR(C, mc["max_iter_float32"], mc["max_iter_float64"], mc["gtol_float64"],
                   polish=SOLVER["polish"], gtol32=SOLVER["gtol32"],
                   hessian_float32=SOLVER["hessian_float32"])
    info = m.fit(X, y[idx], init=init)
    return m, pre, info


def run_mlr_fold(canon, H, S, cols, f, folds, cfg, C_grid, smoke_rows):
    mc = cfg["mlr"]
    y, mid = canon.y, canon.match
    outer_val = set(f.validation_match_ids)

    def rows(match_ids):
        m = np.isin(mid, list(match_ids))
        if smoke_rows:
            idx = np.where(m)[0][::max(1, int(m.sum() // smoke_rows))]
            m = np.zeros_like(m)
            m[idx] = True
        return m

    scores, inner_records = {}, []
    if len(C_grid) > 1:
        inner_folds = [g for g in folds if g.fold_id != f.fold_id]
        ll = {C: 0.0 for C in C_grid}
        cnt = 0
        for held in inner_folds:
            tr_ids = [m for g in inner_folds if g is not held for m in g.validation_match_ids]
            if (set(tr_ids) | set(held.validation_match_ids)) & outer_val:
                raise LeakageError("outer-validation match in an inner set")
            a, b = rows(tr_ids), rows(held.validation_match_ids)
            init = None
            for C in C_grid:                          # ascending C, warm start along the path
                m, pre, info = fit_mlr(H, S, cols, a, y, C, mc, init)
                init = (m.coef_, m.intercept_)
                p = m.predict_proba(M.mlr_design(H[b], S[b], pre))
                with np.errstate(divide="ignore"):
                    ll[C] += float(-np.log(p[np.arange(b.sum()), y[b]]).sum())
                inner_records.append({"held_fold": held.fold_id, **info})
                log(f"  inner held {held.fold_id} C={C}: iters {info['n_iter_float32']}+{info['n_iter_float64']} "
                    f"grad {info['max_abs_gradient']:.1e} conv {info['converged']} ({info['seconds']:.0f}s)")
            cnt += int(b.sum())
        scores = {C: ll[C] / cnt for C in C_grid}
        C = min(C_grid, key=lambda c: (round(scores[c], 12), c))
    else:
        C = C_grid[0]
    tr = rows(f.train_match_ids)
    va = rows(f.validation_match_ids) if smoke_rows else np.isin(mid, list(f.validation_match_ids))
    if set(np.unique(mid[tr])) & outer_val:
        raise LeakageError("outer-validation match in the outer training set")
    m, pre, info = fit_mlr(H, S, cols, tr, y, C, mc)
    log(f"  refit C={C}: iters {info['n_iter_float32']}+{info['n_iter_float64']} grad {info['max_abs_gradient']:.1e} "
        f"conv {info['converged']} ({info['seconds']:.0f}s)")
    if not info["converged"]:
        log("  WARNING: refit did not meet the float64 gradient criterion (recorded in meta.json)")
    proba = m.predict_proba(M.mlr_design(H[va], S[va], pre))
    meta = {"selected_C": C, "inner_pooled_log_loss": scores, "inner_fits": inner_records, "refit": info,
            "train_rows": int(tr.sum()), "validation_rows": int(va.sum()),
            "preprocessor": None if pre is None else {"numeric": pre.numeric, "indicator": pre.indicator,
                                                      "mean": pre.mean.tolist(), "std": pre.std.tolist(),
                                                      "fitted_rows": pre.fitted_rows},
            "design_columns": (["history one-hot"] + (pre.output_names() if pre else []))}
    blob = {"coef": m.coef_, "intercept": m.intercept_}
    import io
    buf = io.BytesIO()
    np.savez(buf, **blob)
    return proba, va, meta, {"model.npz": buf.getvalue()}


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["XGB", "MLR"])
    ap.add_argument("--arm", default="primary", choices=["primary", "tuning_sensitivity", "exploratory"])
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", type=int, default=0, help="rows per fold subset (development smoke test only)")
    ap.add_argument("--polish", default="lbfgs", choices=["lbfgs", "newton"], help="MLR float64 phase")
    ap.add_argument("--gtol32", type=float, default=None, help="MLR float32 L-BFGS-B tolerance (default gtol64/4)")
    ap.add_argument("--yield-margin", type=int, default=1,
                    help="stop before configurations with order index <= (other worker's index + margin)")
    ap.add_argument("--hessian-float32", action="store_true", help="Newton direction from a float32-product Hessian")
    ap.add_argument("--reverse", action="store_true", help="process the configurations in reverse order")
    ap.add_argument("--yield-to-pid", type=int, default=None,
                    help="stop before a configuration that the worker PID is running or will reach next")
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    LOG = OUT_DIR / "logs" / f"training_{args.family}_{args.arm}{'_smoke' if args.smoke else ''}_{stamp}.log"
    runtime = M.assert_runtime_isolation(args.family)
    log(f"start family={args.family} arm={args.arm} pid={os.getpid()} runtime={runtime} "
        f"VECLIB_MAXIMUM_THREADS={os.environ.get('VECLIB_MAXIMUM_THREADS')}")
    canon = load_canonical()
    feats = load_feature_table(manifest=canon.manifest)
    if args.family == "XGB":
        import xgboost
        if xgboost.__version__ != cfg["xgboost"]["version"]:
            raise RuntimeError(f"xgboost {xgboost.__version__} != registered {cfg['xgboost']['version']}")
        runtime = M.assert_runtime_isolation("XGB")
    specs = dict(cfg["configurations"])
    if args.arm == "exploratory":
        specs = exploratory_specs(cfg)
    configs = args.configs or (cfg["order"] if args.arm == "primary" else list(specs) if args.arm == "exploratory" else
                               cfg[{"XGB": "xgboost", "MLR": "mlr"}[args.family]]["tuning_sensitivity"]["configurations"])
    SOLVER.update({"polish": args.polish, "gtol32": args.gtol32, "hessian_float32": args.hessian_float32})
    if args.reverse:
        configs = list(reversed(configs))
    folds = canon.inputs.folds
    for name in configs:
        if args.yield_to_pid is not None:
            pos = other_worker_position(args.yield_to_pid, cfg["order"])
            if pos is not None and cfg["order"].index(name) <= pos + args.yield_margin:
                log(f"yield: worker {args.yield_to_pid} is at {cfg['order'][pos]}; stopping before {name}")
                break
        spec = specs[name]
        H, S, cols = design_inputs(canon, feats, spec)
        for k in args.folds:
            f = next(g for g in folds if g.fold_id == k)
            n_val = int((canon.fold == k).sum()) if not args.smoke else None
            d = ckpt_dir(args.arm, args.family, name, k, bool(args.smoke))
            task = f"{args.arm}|{args.family}|{name}|fold{k}"
            if not args.smoke and is_complete(d, n_val):
                log(f"skip {task}: verified checkpoint exists")
                continue
            if not args.smoke:
                progress.update(task, "running", "training", f"started pid {os.getpid()}", family=args.family,
                                configuration=name, fold=k, arm=args.arm)
            log(f"=== {task}: window {spec['window']}, groups {spec['groups']}, {len(cols)} spatial columns")
            t0 = time.perf_counter()
            try:
                if args.family == "XGB":
                    xc = cfg["xgboost"]
                    cands = [xc["primary_candidate"]] if args.arm != "tuning_sensitivity" else xc["tuning_sensitivity"]["candidates"]
                    proba, va, meta, extra = run_xgb_fold(canon, H, S, f, folds, cfg, cands, args.smoke)
                else:
                    mc = cfg["mlr"]
                    grid = [mc["C"]] if args.arm != "tuning_sensitivity" else mc["tuning_sensitivity"]["C_grid"]
                    proba, va, meta, extra = run_mlr_fold(canon, H, S, cols, f, folds, cfg, grid, args.smoke)
            except Exception as exc:
                if not args.smoke:
                    progress.update(task, "failed", "training", f"{type(exc).__name__}: {exc}")
                raise
            row_id = canon.manifest["row_id"].to_numpy()[va]
            if not np.isfinite(proba).all() or np.abs(proba.sum(1) - 1).max() > 1e-9 or proba.shape[1] != M.K:
                raise RuntimeError(f"{task}: invalid probabilities")
            meta.update({"arm": args.arm, "family": args.family, "configuration": name, "fold": k,
                         "window": spec["window"], "groups": spec["groups"], "spatial_columns": cols,
                         "seconds": time.perf_counter() - t0, "runtime": runtime, "pid": os.getpid(),
                         "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                         "feature_table_sha256": json.loads((OUT_DIR / "tables/feature_table_manifest.json").read_text())["sha256"],
                         "smoke": bool(args.smoke), "finished": datetime.now().isoformat(timespec="seconds"),
                         "mlr_solver": dict(SOLVER) if args.family == "MLR" else None})
            write_ckpt(d, proba, row_id, meta, extra)
            if not args.smoke:
                if not is_complete(d, n_val):
                    raise RuntimeError(f"{task}: checkpoint failed verification after writing")
                progress.update(task, "completed", "training", f"{meta['seconds']:.0f}s", outputs=[str(d.relative_to(ROOT))])
            log(f"done {task} in {time.perf_counter() - t0:.0f}s")
    log("worker finished")


if __name__ == "__main__":
    main()
