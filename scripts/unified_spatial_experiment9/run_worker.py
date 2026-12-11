"""Experiment-9 training worker: ONE model family per process (native-runtime isolation), resumable per
(arm, variant, feature configuration, outer fold [, seed]).

Families and what one fold does (only the outer-training matches of fold k are used for fitting):
  XGB / MLR : experiment 8's fold functions, imported unchanged (``run_xgb_fold`` / ``run_mlr_fold``) with
              experiment 8's registered protocol; MLR with the validated Newton polish.
  MLP / LSTM: fixed registered candidate, early stopping on the 6B/6C stopping matches; LSTM configurations
              without history are trained as ``FusionHead``.
  RF        : one 200-tree forest per fold, two variants written (RF-orig, RF-mix).
  HNB       : hybrid naive Bayes, Lidstone alpha by nested leave-one-inner-fold-out CV (both continuous
              likelihood variants, HNB-hist and HNB-gauss).
  SMARKOV   : spatially conditioned Markov chain on S-DISC configurations (alpha by nested CV).
  HMM       : windowed-filtering categorical HMM (exploratory), event and zone emissions.

Usage:
  python -u scripts/unified_spatial_experiment9/run_worker.py --family MLP [--arm primary] [--configs ...]
         [--folds 0 1 2 3 4] [--replicate 0] [--smoke N]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.sequence_models.splits import LeakageError  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402

LOG: Path | None = None
FAMILY_VARIANTS = {"XGB": ["XGB"], "MLR": ["MLR"], "MLP": ["MLP"], "LSTM": ["LSTM", "FusionHead"],
                   "RF": ["RF-orig", "RF-mix"], "HNB": ["HNB-hist", "HNB-gauss", "HNB-hist-T", "HNB-gauss-T"], "SMARKOV": ["SMARKOV"], "HMM": ["HMM"]}
GK_REPLACE = {c: f"{c}_excl_gk" for c in ("nearest_opponent_distance", "opponents_within_5m", "opponents_within_10m",
                                          "opponents_within_15m")}


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def assert_isolation(family: str) -> dict:
    mods = sys.modules
    if family in ("MLP", "LSTM") and "xgboost" in mods:
        raise RuntimeError("torch worker must not load xgboost")
    if family not in ("MLP", "LSTM") and "torch" in mods:
        raise RuntimeError("non-torch worker has loaded torch (duplicate OpenMP runtime hazard)")
    if family not in ("XGB",) and "xgboost" in mods:
        raise RuntimeError(f"{family} worker has loaded xgboost")
    return {"family": family, "torch_loaded": "torch" in mods, "xgboost_loaded": "xgboost" in mods,
            "sklearn_ensemble_loaded": "sklearn.ensemble" in mods}


# ------------------------------------------------------------------------------------------ configurations
def config_table(arm: str, cfg: dict) -> dict[str, R.FeatureConfig]:
    if arm in ("primary", "tuning_sensitivity", "seed_sensitivity", "rf_lambda_inner_cv"):
        return {**R.feature_configurations(cfg), **R.discrete_configurations(cfg)}
    if arm == "exploratory":
        out = dict(R.logo_configurations("H5+S-GEO+S-VIS"))
        out["H1+S-LOCAL-exclGK"] = R.FeatureConfig("H1+S-LOCAL-exclGK", 1, ("S-LOCAL",), kind="exploratory")
        return out
    raise KeyError(arm)


def design(canon, feats, fc: R.FeatureConfig):
    H = canon.history_ids(fc.window)
    cols = fc.spatial_columns
    if fc.name.endswith("-exclGK"):
        cols = [GK_REPLACE.get(c, c) for c in cols]
    S = feats[cols].to_numpy(np.float64) if cols else np.zeros((len(H), 0))
    return H, S, cols


# ------------------------------------------------------------------------------------------ inner CV helper
def inner_splits(canon, f, folds):
    mid = canon.match
    outer_val = set(f.validation_match_ids)
    inner = [g for g in folds if g.fold_id != f.fold_id]
    out = []
    for held in inner:
        tr_ids = [m for g in inner if g is not held for m in g.validation_match_ids]
        if (set(tr_ids) | set(held.validation_match_ids)) & outer_val:
            raise LeakageError("outer-validation match in an inner set")
        out.append((np.isin(mid, tr_ids), np.isin(mid, list(held.validation_match_ids)), held.fold_id))
    return out


def strict_ll(p, y) -> tuple[float, int]:
    with np.errstate(divide="ignore"):
        v = -np.log(p[np.arange(len(y)), y])
    return float(v.sum()), int(len(y))


def select_by_inner_cv(fit_predict, grid, splits, y) -> tuple[float, dict]:
    ll = {g: 0.0 for g in grid}
    n = 0
    for a, b, _ in splits:
        for g in grid:
            s, _ = strict_ll(fit_predict(g, a, b), y[b])
            ll[g] += s
        n += int(b.sum())
    scores = {g: ll[g] / n for g in grid}
    best = min(grid, key=lambda g: (round(scores[g], 12), grid.index(g)))
    return best, scores


# ------------------------------------------------------------------------------------------ families
def fit_temperature(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """T > 0 minimising the strict NLL of softmax(z / T) (1-D, bounded in log T)."""
    from scipy.optimize import minimize_scalar

    def nll(logt):
        zz = z / np.exp(logt)
        zz = zz - zz.max(axis=1, keepdims=True)
        return float(-(zz[np.arange(len(y)), y] - np.log(np.exp(zz).sum(axis=1))).mean())
    r = minimize_scalar(nll, bounds=(np.log(1e-2), np.log(1e3)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x)), float(r.fun)


def fold_hnb(canon, feats, fc, f, folds, cfg, tr, va):
    from src.unified_spatial_experiment9.models_count import HybridNB, logsumexp_normalise
    H, S, cols = design(canon, feats, fc)
    y = canon.y
    hc = cfg["families"]["HNB"]
    splits = inner_splits(canon, f, folds)
    out = {}
    for variant, cont in (("HNB-hist", "hist"), ("HNB-gauss", "gauss")):
        if cont == "gauss" and not cols:
            # without spatial columns both variants are the categorical NB: computed once, written twice
            out["HNB-gauss"] = out["HNB-hist"]
            out["HNB-gauss-T"] = out["HNB-hist-T"]
            continue
        inner_z = {}

        def fp(alpha, a, b, cont=cont):
            z = HybridNB(alpha, cols, cont, hc["n_bins"], hc["count_cap"]).fit(H[a], S[a], y[a]).joint_log(H[b], S[b])
            inner_z[(alpha, int(np.flatnonzero(b)[0]))] = z
            return logsumexp_normalise(z)
        best, scores = select_by_inner_cv(fp, list(hc["alpha_grid"]), splits, y)
        zin = np.concatenate([inner_z[(best, int(np.flatnonzero(b)[0]))] for _, b, _ in splits])
        yin = np.concatenate([y[b] for _, b, _ in splits])
        T, inner_T_ll = fit_temperature(zin, yin)
        m = HybridNB(best, cols, cont, hc["n_bins"], hc["count_cap"]).fit(H[tr], S[tr], y[tr])
        z = m.joint_log(H[va], S[va])
        p = logsumexp_normalise(z)
        pT = logsumexp_normalise(z / T)
        base = {"selected_alpha": best, "inner_pooled_log_loss": scores, "spatial_columns": cols,
                "n_levels": m.disc.n_levels if cols else [], "feature_types": m.disc.types if cols else []}
        out[variant] = (p, {**base, "mean_max_probability": float(p.max(axis=1).mean())}, {})
        out[variant + "-T"] = (pT, {**base, "temperature": T, "inner_log_loss_at_T": inner_T_ll,
                                    "mean_max_probability": float(pT.max(axis=1).mean())}, {})
    return out


def fold_smarkov(canon, feats, fc, f, folds, cfg, tr, va):
    from src.unified_spatial_experiment9.models_count import DISCRETE_LEVELS, SpatialMarkov, discrete_state
    H = canon.history_ids(fc.window)
    q = discrete_state(fc.discrete, feats)
    y = canon.y
    mc = cfg["families"]["SMARKOV"]
    L = DISCRETE_LEVELS[fc.discrete]

    def fp(alpha, a, b):
        return SpatialMarkov(alpha, mc["min_context_count"], L).fit(H[a], q[a], y[a]).predict_proba(H[b], q[b])
    best, scores = select_by_inner_cv(fp, list(mc["alpha_grid"]), inner_splits(canon, f, folds), y)
    m = SpatialMarkov(best, mc["min_context_count"], L).fit(H[tr], q[tr], y[tr])
    p = m.predict_proba(H[va], q[va])
    lv = m.level_used
    return {"SMARKOV": (p, {"selected_alpha": best, "inner_pooled_log_loss": scores, "discrete": fc.discrete,
                            "share_rows_by_level": {int(j): float((lv == j).mean()) for j in np.unique(lv)}}, {})}


def hmm_sequences(canon, feats, match_ids, with_zone: bool):
    """Training sequences (one per match period) of ALL canonical events of the given matches; zones from the
    current-event feature table where available (eligible rows), else missing (-1, marginalised)."""
    tb = canon.inputs.table
    sub = tb[tb["match_id"].isin(list(match_ids))].sort_values(["match_id", "period", "seq_pos"])
    zone = None
    if with_zone:
        zmap = dict(zip(canon.manifest["current_event_id"].to_numpy(), feats["actor_pitch_zone"].to_numpy()))
        zone = np.array([int(zmap[e]) if e in zmap else -1 for e in sub["event_id"].to_numpy()], dtype=np.int64)
    ev, zn = [], []
    for _, idx in sub.groupby(["match_id", "period"], sort=True).indices.items():
        ev.append(sub["symbol_id"].to_numpy()[idx].astype(np.int64))
        if with_zone:
            zn.append(zone[idx])
    return ev, (zn if with_zone else None)


def fold_hmm(canon, feats, fc, f, folds, cfg, tr, va):
    from src.sequence_models.categorical_hmm import CategoricalHMM
    from src.unified_spatial_experiment9.models_count import discrete_state, hmm_window_predict
    hc = cfg["families"]["HMM"]
    with_zone = fc.discrete == "S-DISC-ZONE"
    ev, zn = hmm_sequences(canon, feats, f.train_match_ids, with_zone)
    t0 = time.perf_counter()
    m = CategoricalHMM(n_states=int(hc["n_states"]), n_events=15, emission="factorized" if with_zone else "event",
                       n_zones=9 if with_zone else 0, pseudo_count=float(hc["pseudo_count"]),
                       max_iter=int(hc["max_iter"]), tol=float(hc["tol"]), seed=int(hc["seeds"][0]),
                       init_self_transition=float(hc["init_self_transition"]))
    m.fit(ev, zn)
    H = canon.history_ids(fc.window)
    seq_pos = canon.manifest["seq_pos"].to_numpy()
    zt = discrete_state("S-DISC-ZONE", feats) if with_zone else None
    p = hmm_window_predict(m, H[va], seq_pos[va], None if zt is None else zt[va])
    rec = m.record.__dict__ if m.record is not None else {}
    return {"HMM": (p, {"fit_seconds": time.perf_counter() - t0, "fit_record": {k: v for k, v in rec.items() if k != "history"},
                        "n_train_sequences": len(ev)}, {"hmm.json": json.dumps(m.to_dict()).encode()})}


def fold_rf(canon, feats, fc, f, folds, cfg, tr, va, smoke):
    from src.spatial_experiment8.models import history_onehot
    from src.unified_spatial_experiment9 import models_rf as RFm
    rc = cfg["families"]["RF"]
    H, S, cols = design(canon, feats, fc)
    X = RFm.rf_design(history_onehot(H), S)
    y = canon.y
    seeds = [C.derive_seed(rc["seed"], f.fold_id, c, int(hashlib.sha256(fc.name.encode()).hexdigest()[:8], 16))
             for c in range(int(rc["chunks"]))]
    cand = dict(rc["candidate"])
    if smoke:
        cand["n_estimators"] = 8
    n_jobs = int(os.environ.get("E9_RF_NJOBS", rc["n_jobs"]))          # bitwise neutral (perf. amendment)
    res = RFm.fit_predict_forest(X[tr], y[tr], X[va], cand, seeds, n_jobs, log=log)
    pi = RFm.class_prior(y[tr])
    lam, scores = RFm.select_lambda(res["p_oob"][res["has_oob"]], y[tr][res["has_oob"]], pi, list(rc["lambda_grid"]))
    p_orig = res["p_val"]
    p_mix = RFm.mix(p_orig, pi, lam)
    pt = p_orig[np.arange(len(p_orig)), y[va]]
    common = {"candidate": cand, "seeds": seeds, "n_features": int(X.shape[1]), "spatial_columns": cols,
              "mean_leaves": res["mean_leaves"], "max_depth_reached": res["max_depth_reached"],
              "fit_seconds": res["fit_seconds"], "oob_count_min": res["oob_count_min"],
              "n_zero_entries_orig": int((p_orig == 0).sum()), "n_true_class_zero_orig": int((pt == 0).sum()),
              "selected_lambda": lam, "oob_log_loss_by_lambda": scores, "class_prior_pi": pi.tolist(), "n_jobs": n_jobs}
    return {"RF-orig": (p_orig, {**common, "variant": "RF-orig"}, {}),
            "RF-mix": (p_mix, {**common, "variant": "RF-mix"}, {})}


def fold_rf_lambda_inner_cv(canon, feats, fc, f, folds, cfg, tr, va):
    """Sensitivity arm: lambda of RF-mix chosen by match-grouped inner CV (4 inner folds of the outer-training
    matches; each inner forest uses the registered candidate and its own seeds, pi from the inner-training rows)
    instead of the OOB rule. The outer forest is the primary RF's (its stored RF-orig fold predictions are
    re-used, verified); only lambda differs, so the arm isolates the lambda-selection rule."""
    from src.spatial_experiment8.models import history_onehot
    from src.unified_spatial_experiment9 import models_rf as RFm
    rc = cfg["families"]["RF"]
    d0 = C.ckpt_dir("primary", "RF-orig", fc.name, f.fold_id)
    if not C.is_complete(d0, int(va.sum())):
        raise RuntimeError(f"{d0}: primary RF-orig checkpoint required before the lambda inner-CV arm")
    p_orig = np.load(d0 / "proba.npy")
    if not np.array_equal(np.load(d0 / "row_id.npy"), canon.manifest["row_id"].to_numpy()[va]):
        raise RuntimeError("primary RF-orig rows differ from the outer-validation rows")
    meta0 = json.loads((d0 / "meta.json").read_text())
    H, S, cols = design(canon, feats, fc)
    X = RFm.rf_design(history_onehot(H), S)
    y = canon.y
    grid = [float(v) for v in rc["lambda_grid"]]
    tot = {lam: 0.0 for lam in grid}
    n = 0
    per_split = []
    for a, b, held in inner_splits(canon, f, folds):
        seeds = [C.derive_seed(rc["seed"], f.fold_id, 100 + held, c, int(hashlib.sha256(fc.name.encode()).hexdigest()[:8], 16))
                 for c in range(int(rc["chunks"]))]
        res = RFm.fit_predict_forest(X[a], y[a], X[b], dict(rc["candidate"]), seeds,
                                     int(os.environ.get("E9_RF_NJOBS", rc["n_jobs"])), log=log)
        pi_in = RFm.class_prior(y[a])
        pt = res["p_val"][np.arange(int(b.sum())), y[b]]
        for lam in grid:
            with np.errstate(divide="ignore"):
                tot[lam] += float(-np.log((1 - lam) * pt + lam * pi_in[y[b]]).sum())
        n += int(b.sum())
        per_split.append({"held_inner_fold": int(held), "n_rows": int(b.sum()), "n_true_class_zero": int((pt == 0).sum())})
        log(f"    inner fold {held} done")
    scores = {lam: tot[lam] / n for lam in grid}
    lam = min(grid, key=lambda v: (round(scores[v], 12), v))
    pi = np.asarray(meta0["class_prior_pi"])
    p_mix = RFm.mix(p_orig, pi, lam)
    return {"RF-mix": (p_mix, {"selection": "match-grouped inner CV (pooled strict log loss)", "selected_lambda": lam,
                               "inner_pooled_log_loss_by_lambda": scores, "inner_splits": per_split,
                               "primary_selected_lambda_oob": meta0["selected_lambda"], "class_prior_pi": pi.tolist(),
                               "outer_forest": "primary RF-orig checkpoint " + str(d0.relative_to(ROOT)),
                               "spatial_columns": cols}, {})}


def fold_neural(kind, canon, feats, fc, f, folds, cfg, tr, va, replicate, cand, smoke, resume_dir):
    import torch
    from src.spatial_experiment8.models import SpatialPreprocessor
    from src.unified_spatial_experiment9 import models_neural as NN
    tcfg = dict(cfg["families"]["neural_training"])
    threads = int(os.environ.get("E9_TORCH_THREADS", tcfg["num_threads"]))   # bitwise neutral (perf. amendment)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    H, S, cols = design(canon, feats, fc)
    y = canon.y
    mid = canon.match
    fit_m, stop_m = C.stopping_matches(f.train_match_ids, f.fold_id, float(tcfg["stopping_fraction"]))
    if set(stop_m) & set(f.validation_match_ids) or set(fit_m) & set(f.validation_match_ids):
        raise LeakageError("stopping / fit matches overlap the outer validation fold")
    fit = np.isin(mid, fit_m)
    stop = np.isin(mid, stop_m)
    if smoke:
        fit &= np.cumsum(fit) <= smoke
        stop &= np.cumsum(stop) <= max(2000, smoke // 5)
        tcfg["max_epochs"] = 2
    pre = SpatialPreprocessor(cols).fit(S[tr]) if cols else None
    seed = C.derive_seed(tcfg["seed"], f.fold_id, replicate, int(hashlib.sha256(f"{kind}|{fc.name}".encode()).hexdigest()[:8], 16),
                         int(hashlib.sha256(json.dumps(cand, sort_keys=True).encode()).hexdigest()[:8], 16))
    # memory (performance amendment 2026-12-09 20:40): the preprocessing and the input encoding are row-wise, so
    # building them for the fit / stop / validation rows separately gives values identical to building them for all
    # rows and indexing (verified bitwise by re-running a completed fold); avoids full-size float copies.
    def rows(m):
        Zm = (pre.transform(S[m]) if pre else np.zeros((int(m.sum()), 0))).astype(np.float32)
        return NN.model_inputs(kind, H[m]), torch.from_numpy(Zm), torch.from_numpy(y[m])
    A_f, Z_f, Y_f = rows(fit)
    A_s, Z_s, Y_s = rows(stop)
    d_in = int(Z_f.shape[1])
    del S
    task_hb = f"{kind}|{fc.name}|fold{f.fold_id}"
    res = NN.train(kind, fc.window, d_in, cand, tcfg, seed, A_f, Z_f, Y_f, A_s, Z_s, Y_s,
                   resume_path=resume_dir / "resume.pt" if resume_dir else None, log=log,
                   heartbeat=lambda m: C.heartbeat(HB_TASK[0], m) if HB_TASK[0] else None)
    del A_f, Z_f, Y_f, A_s, Z_s, Y_s
    _, S, _ = design(canon, feats, fc)                                   # rebuilt for the validation rows
    A_v, Z_v, _ = rows(va)
    p = NN.predict_proba(res["model"], A_v, Z_v)
    variant = kind if (kind == "MLP" or fc.window) else "FusionHead"
    meta = {"candidate": cand, "seed": seed, "replicate": replicate, "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"], "stop_reason": res["stop_reason"], "best_stop_log_loss": res["best_stop_log_loss"],
            "history": res["history"], "fit_rows": int(fit.sum()), "stop_rows": int(stop.sum()), "stop_matches": stop_m,
            "n_parameters": res["n_parameters"], "d_spatial_input": d_in, "spatial_columns": cols,
            "preprocessor": None if pre is None else {"numeric": pre.numeric, "indicator": pre.indicator,
                                                      "fitted_rows": pre.fitted_rows},
            "train_seconds": res["seconds"], "torch_threads": torch.get_num_threads(), "task": task_hb,
            "device": "cpu", "row_subset_preprocessing": True}
    return {variant: (p, meta, {"model.pt": NN.state_bytes(res["model"])})}


HB_TASK = [None]


# ------------------------------------------------------------------------------------------ XGB / MLR via experiment 8
def exp8_module():
    import importlib
    return importlib.import_module("scripts.spatial_experiment8.run_training")


def fold_exp8(family, canon, feats, fc, f, folds, cfg, arm, smoke):
    rt = exp8_module()
    rt.LOG = LOG
    cfg8 = yaml.safe_load((ROOT / cfg["experiment8_config"]).read_text())
    H, S, cols = design(canon, feats, fc)
    if family == "XGB":
        xc = cfg8["xgboost"]
        cands = [xc["primary_candidate"]] if arm != "tuning_sensitivity" else xc["tuning_sensitivity"]["candidates"]
        proba, va, meta, extra = rt.run_xgb_fold(canon, H, S, f, folds, cfg8, cands, smoke)
    else:
        sol = cfg["families"]["MLR"]["solver"]
        rt.SOLVER.update({"polish": sol["polish"], "gtol32": sol["gtol32"], "hessian_float32": sol["hessian_float32"]})
        mc = cfg8["mlr"]
        grid = [mc["C"]] if arm != "tuning_sensitivity" else mc["tuning_sensitivity"]["C_grid"]
        proba, va, meta, extra = rt.run_mlr_fold(canon, H, S, cols, f, folds, cfg8, grid, smoke)
        meta["mlr_solver"] = dict(rt.SOLVER)
    meta["experiment8_config_sha256"] = hashlib.sha256((ROOT / cfg["experiment8_config"]).read_bytes()).hexdigest()
    meta["spatial_columns"] = cols
    return {family: (proba, meta, extra)}, va


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(FAMILY_VARIANTS))
    ap.add_argument("--arm", default="primary",
                    choices=["primary", "tuning_sensitivity", "seed_sensitivity", "exploratory", "rf_lambda_inner_cv"])
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--candidate", type=int, default=None, help="tuning arm: index of the registered candidate")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    cfg = R.load_config()
    if args.family == "XGB":
        import xgboost  # noqa: F401  (loaded first and alone)
    runtime = assert_isolation(args.family)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (C.OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    LOG = C.OUT_DIR / "logs" / f"worker_{args.family}_{args.arm}{'_smoke' if args.smoke else ''}_{stamp}.log"
    log(f"start family={args.family} arm={args.arm} pid={os.getpid()} runtime={runtime}")
    canon, feats = C.load_inputs()
    table = config_table(args.arm, cfg)
    variants = FAMILY_VARIANTS[args.family]
    names = args.configs or [n for n, fc in table.items()
                             if any(R.compatibility(R.VARIANTS[v], fc)[0] for v in variants)]
    folds = canon.inputs.folds
    arm_dir = args.arm if not args.smoke else "smoke"
    suffix = ""
    cand = None
    if args.family in ("MLP", "LSTM"):
        fam = cfg["families"][args.family]
        if args.family == "MLP":
            cand = dict(fam["candidate"])
        else:
            cand = {**fam["lstm"], "head_hidden": fam["head"]["hidden"], "dropout": fam["head"]["dropout"], **fam["optim"]}
        if args.arm == "tuning_sensitivity":
            cl = cfg["sensitivity"]["neural_tuning"][f"{args.family}_candidates"][args.candidate]
            cand = {**cand, **cl}
            suffix = f"__cand{args.candidate}"
        if args.arm == "seed_sensitivity":
            suffix = f"__seed{args.replicate}"
    for name in names:
        fc = table[name]
        app = [v for v in variants if R.compatibility(R.VARIANTS[v], fc)[0]] or \
              ([v for v in variants if v == "FusionHead"] if args.family == "LSTM" else [])
        if not app and args.arm != "exploratory":
            log(f"skip {name}: no applicable variant of {args.family}")
            continue
        for k in args.folds:
            f = next(g for g in folds if g.fold_id == k)
            va = canon.fold == k
            tr = np.isin(canon.match, list(f.train_match_ids))
            if set(np.unique(canon.match[tr])) & set(f.validation_match_ids):
                raise LeakageError("outer-validation match in the outer-training rows")
            n_val = int(va.sum())
            out_variants = app or variants[:1]
            if args.arm == "rf_lambda_inner_cv":
                if args.family != "RF":
                    raise SystemExit("the rf_lambda_inner_cv arm is defined for the RF family only")
                out_variants = ["RF-mix"]
            dirs = {v: C.ckpt_dir(arm_dir, v + suffix, name, k) for v in out_variants}
            if not args.smoke and all(C.is_complete(d, n_val) for d in dirs.values()):
                log(f"skip {args.family}|{name}|fold{k}{suffix}: verified checkpoint exists")
                continue
            task = f"{args.arm}|{args.family}{suffix}|{name}|fold{k}"
            lock = None
            if not args.smoke:
                lock = C.claim(task)
                if lock is None:
                    log(f"skip {task}: claimed by another live worker")
                    continue
                if all(C.is_complete(d, n_val) for d in dirs.values()):    # finished by another worker meanwhile
                    C.release(lock)
                    log(f"skip {task}: verified checkpoint exists")
                    continue
            try:
                run_fold(args, task, name, fc, f, folds, k, canon, feats, cfg, tr, va, n_val, dirs, arm_dir, suffix, cand, runtime)
            finally:
                C.release(lock)
    log("worker finished")


def run_fold(args, task, name, fc, f, folds, k, canon, feats, cfg, tr, va, n_val, dirs, arm_dir, suffix, cand, runtime):
            HB_TASK[0] = None if args.smoke else task
            if not args.smoke:
                C.update(task, "running", "training", f"started pid {os.getpid()}", pid=os.getpid(), family=args.family,
                         configuration=name, fold=k, arm=args.arm, checkpoint=str(next(iter(dirs.values())).relative_to(ROOT)))
            log(f"=== {task}: window {fc.window}, spatial {fc.spatial} discrete {fc.discrete}")
            t0 = time.perf_counter()
            try:
                if args.family in ("XGB", "MLR"):
                    res, va_mask = fold_exp8(args.family, canon, feats, fc, f, folds, cfg, args.arm, args.smoke)
                    va = va_mask
                elif args.family == "HNB":
                    res = fold_hnb(canon, feats, fc, f, folds, cfg, tr, va)
                elif args.family == "SMARKOV":
                    res = fold_smarkov(canon, feats, fc, f, folds, cfg, tr, va)
                elif args.family == "HMM":
                    res = fold_hmm(canon, feats, fc, f, folds, cfg, tr, va)
                elif args.family == "RF" and args.arm == "rf_lambda_inner_cv":
                    res = fold_rf_lambda_inner_cv(canon, feats, fc, f, folds, cfg, tr, va)
                elif args.family == "RF":
                    res = fold_rf(canon, feats, fc, f, folds, cfg, tr, va, args.smoke)
                else:
                    rdir = C.ART_DIR / "resume" / arm_dir / f"{args.family}{suffix}" / name.replace("+", "_") / f"fold{k}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    res = fold_neural(args.family, canon, feats, fc, f, folds, cfg, tr, va, args.replicate, cand,
                                      args.smoke, rdir)
            except Exception as exc:
                if not args.smoke:
                    C.update(task, "failed", "training", f"{type(exc).__name__}: {exc}")
                raise
            row_id = canon.manifest["row_id"].to_numpy()[va]
            for v, (p, meta, extra) in res.items():
                if p.shape != (len(row_id), C.K) or not np.isfinite(p).all() or np.abs(p.sum(1) - 1).max() > 1e-9 \
                        or (p < 0).any():
                    raise RuntimeError(f"{task}/{v}: invalid probabilities")
                meta = {**meta, "arm": args.arm, "variant": v, "family": args.family, "configuration": name, "fold": k,
                        "window": fc.window, "spatial_groups": list(fc.spatial), "discrete": fc.discrete,
                        "seconds": time.perf_counter() - t0, "runtime": runtime, "pid": os.getpid(),
                        "config_sha256": C.config_sha256(), "feature_table_sha256": C.FEATURE_TABLE_SHA256,
                        "smoke": bool(args.smoke), "finished": datetime.now().isoformat(timespec="seconds"),
                        "train_rows": int(tr.sum()), "validation_rows": int(len(row_id))}
                d = C.ckpt_dir(arm_dir, v + suffix, name, k)
                C.write_ckpt(d, p, row_id, meta, extra)
                if not args.smoke and not C.is_complete(d, n_val):
                    raise RuntimeError(f"{task}/{v}: checkpoint failed verification after writing")
            if not args.smoke:
                C.update(task, "completed", "training", f"{time.perf_counter() - t0:.0f}s",
                         outputs=[str(C.ckpt_dir(arm_dir, v + suffix, name, k).relative_to(ROOT)) for v in res])
                rdir = C.ART_DIR / "resume" / arm_dir / f"{args.family}{suffix}" / name.replace("+", "_") / f"fold{k}"
                if (rdir / "resume.pt").exists():
                    (rdir / "resume.pt").unlink()
            log(f"done {task} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
