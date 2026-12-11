r"""Fold-level nested cross-validation for MLP, LSTM and Random Forest on any window H1/H2/H5.

Each call ``run_fold(family, feature, fold_id, ...)`` performs, for ONE outer fold, exactly
the protocol of the historical H5 experiment of that family:

- MLP  (experiment 6B): candidates A-H of ``configs/mlp_h5_experiment6b_v1.yaml``;
- LSTM (experiment 6C): candidates A-H of ``configs/lstm_h5_experiment6c_v1.yaml``;
- RF   (experiment 7):  candidates A-H of ``configs/random_forest_h5_experiment7_v1.yaml``;

i.e. leave-one-inner-fold-out over the 4 outer-training folds, selection by pooled
inner-validation log loss (strict, unclipped), refit of the selected candidate on the
outer-training matches with 1 + 2 seed replicates, one prediction of the outer-validation rows.
Seeds follow ``numpy.random.SeedSequence`` of (base 20261123, fold, inner + 1 | 0, candidate,
replicate), and early-stopping subsets (MLP/LSTM) of (base, 7, fold, inner + 1 | 0): the same
matches as in 6B/6C for every window. Only the input window differs.

Implementation reuse:
- LSTM: ``lstm_h5_experiment.LSTMH5`` and ``lstm_h5_experiment.train_fit`` are used UNCHANGED
  (both are independent of the sequence length; only the H5-specific input validation is replaced).
- MLP: ``mlp_h5_experiment.MLP`` hard-codes 79 inputs, so ``MLPw`` below is the same network with
  the input width as a parameter (same parameter creation order, so for 79 inputs it is
  bit-identical to 6B's network; verified in ``verify_generic_trainers.py``) and ``train_fit_mlp``
  is 6B's ``train_fit`` with ``build_model`` replaced.
- RF: ``random_forest_h5_experiment.make_forest`` / ``canonical_proba`` / ``check_proba`` unchanged.

Checkpoints: every completed fit is written atomically (``*.done.pt`` / ``*.done.npz``); neural
fits additionally checkpoint every epoch boundary; a completed fold is written as ``fold<k>.npz``
plus ``fold<k>.json``. A restarted job resumes from these files.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from src.sequence_models import lstm_h5_experiment as lstm_mod
from src.sequence_models import mlp_h5_experiment as mlp_mod
from src.sequence_models import random_forest_h5_experiment as rf_mod
from src.sequence_models.event_history import N_CATEGORIES, PAD, HistoryError, aggregate_cells, encode
from src.sequence_models.mlp_h5_experiment import (Interrupted, NumericalError, derive_seed, load_checked, save_atomic,
                                                   state_copy, stopping_split)
from src.sequence_models.splits import FoldAssignment, LeakageError
from src.sequence_models.xgboost_experiment import softmax64
from src.sequence_models.xgboost_h2_experiment import atomic_write_bytes, sha256_bytes
from src.utils.paths import PROJECT_ROOT

from .registry import FEATURES, K

PROTOCOL_CONFIGS = {"MLP": "configs/mlp_h5_experiment6b_v1.yaml", "LSTM": "configs/lstm_h5_experiment6c_v1.yaml",
                    "RF": "configs/random_forest_h5_experiment7_v1.yaml"}


def load_protocol(family: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / PROTOCOL_CONFIGS[family]).read_text(encoding="utf-8"))


# ============================================================================ generic MLP
def widths(window: int) -> list[int]:
    return [N_CATEGORIES] * (window - 1) + [K]


def column_indices(ids: np.ndarray) -> np.ndarray:
    """(n, w) active column of each block in the one-hot layout of ``event_history.encode``."""
    ids = np.asarray(ids, dtype=np.int64)
    w = widths(ids.shape[1])
    if (ids[:, -1] == PAD).any():
        raise HistoryError("the current event e_t can never be padding")
    for j, width in enumerate(w):
        if (ids[:, j] < 0).any() or (ids[:, j] >= width).any():
            raise HistoryError("category outside the vocabulary")
    return ids + np.r_[0, np.cumsum(w)[:-1]].astype(np.int64)


class MLPw(nn.Module):
    """6B's MLP with a variable one-hot input width (``n_input`` = 15 + 16 (w - 1))."""

    def __init__(self, n_input: int, hidden: list[int], dropout: float = 0.0):
        super().__init__()
        self.n_input, self.hidden, self.dropout_p = int(n_input), [int(h) for h in hidden], float(dropout)
        self.first = nn.Embedding(self.n_input, self.hidden[0])
        self.first_bias = nn.Parameter(torch.empty(self.hidden[0]))
        bound = 1.0 / np.sqrt(self.n_input)                 # = nn.Linear(n_input, H_1) default
        nn.init.uniform_(self.first.weight, -bound, bound)
        nn.init.uniform_(self.first_bias, -bound, bound)
        layers: list[nn.Module] = []
        sizes = self.hidden + [K]
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.ReLU(), nn.Dropout(self.dropout_p), nn.Linear(a, b)]
        self.body = nn.Sequential(*layers)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.body(self.first(idx).sum(dim=1) + self.first_bias)


def build_mlp(n_input: int, candidate: dict, seed: int) -> MLPw:
    torch.manual_seed(seed)
    return MLPw(n_input, candidate["hidden"], candidate["dropout"])


def mlp_from_state(n_input: int, candidate: dict, state: dict) -> MLPw:
    m = MLPw(n_input, candidate["hidden"], candidate["dropout"])
    m.load_state_dict(state)
    m.eval()
    return m


def train_fit_mlp(key: str, n_input: int, X: torch.Tensor, y: torch.Tensor, train_rows: np.ndarray, stop_rows: np.ndarray,
                  candidate: dict, tcfg: dict, seed: int, ckpt_path: Path | None = None, identifiers: dict | None = None,
                  interrupt_after: int | None = None, log=None) -> mlp_mod.FitResult:
    """``mlp_h5_experiment.train_fit`` with the network built by ``build_mlp`` (any width)."""
    t0 = time.perf_counter()
    xtr, ytr = X[train_rows], y[train_rows]
    xst, yst = X[stop_rows], y[stop_rows]
    if len(ytr) == 0 or len(yst) == 0:
        raise ValueError(f"{key}: empty training or stopping set")
    ident = {**(identifiers or {}), "fit_key": key, "candidate": json.dumps(candidate, sort_keys=True), "seed": seed,
             "train_rows_sha256": sha256_bytes(np.ascontiguousarray(train_rows, dtype=np.int64).tobytes()),
             "stop_rows_sha256": sha256_bytes(np.ascontiguousarray(stop_rows, dtype=np.int64).tobytes())}
    model = build_mlp(n_input, candidate, seed)
    opt = mlp_mod.make_optimizer(model, candidate, tcfg)
    start_epoch, best, best_epoch, bad, history = 0, float("inf"), 0, 0, []
    best_state = state_copy(model)
    resumed = 0
    if ckpt_path is not None and ckpt_path.exists():
        ck = load_checked(ckpt_path, ident, key)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, best_epoch, bad = ck["epoch"], ck["best"], ck["best_epoch"], ck["bad"]
        history, best_state = ck["history"], ck["best_state"]
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        resumed = start_epoch
        if log:
            log(f"{key}: resumed at epoch boundary {start_epoch}")
    if start_epoch == 0:
        history.append({"epoch": 0, "train_loss": None, "stop_log_loss": mlp_mod.mean_nll(model, xst, yst), "seconds": 0.0})
        best = history[0]["stop_log_loss"]
    bs, n = int(tcfg["batch_size"]), len(ytr)
    reason = "max_epochs"
    if bad >= int(tcfg["patience"]):
        reason = "patience"
    for epoch in range(start_epoch, int(tcfg["max_epochs"]) if reason == "max_epochs" else start_epoch):
        te = time.perf_counter()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(derive_seed(seed, 1, epoch)))
        torch.manual_seed(derive_seed(seed, 2, epoch))
        np.random.seed(derive_seed(seed, 3, epoch))
        random.seed(derive_seed(seed, 4, epoch))
        model.train()
        loss_sum = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(xtr[b]), ytr[b])
            if not torch.isfinite(loss):
                raise NumericalError(f"{key}: non-finite loss at epoch {epoch + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise NumericalError(f"{key}: non-finite gradient at epoch {epoch + 1}")
            opt.step()
            loss_sum += loss.detach().item() * len(b)
        stop_ll = mlp_mod.mean_nll(model, xst, yst)
        if not np.isfinite(stop_ll) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise NumericalError(f"{key}: non-finite parameters or stopping loss at epoch {epoch + 1}")
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / n, "stop_log_loss": stop_ll,
                        "seconds": time.perf_counter() - te})
        if stop_ll < best - float(tcfg["min_delta"]):
            best, best_epoch, bad, best_state = stop_ll, epoch + 1, 0, state_copy(model)
        else:
            bad += 1
        if ckpt_path is not None:
            save_atomic(ckpt_path, {"identifiers": ident, "epoch": epoch + 1, "model": model.state_dict(),
                                    "optimizer": opt.state_dict(), "best": best, "best_epoch": best_epoch, "bad": bad,
                                    "best_state": best_state, "history": history, "torch_rng": torch.get_rng_state(),
                                    "numpy_rng": np.random.get_state(), "python_rng": random.getstate()})
        if log:
            log(f"{key}: epoch {epoch + 1} train {loss_sum / n:.5f} stop {stop_ll:.5f} best@{best_epoch} "
                f"({time.perf_counter() - te:.1f}s)")
        if interrupt_after is not None and epoch + 1 == interrupt_after:
            raise Interrupted(f"{key}: simulated interruption after epoch {epoch + 1}")
        if bad >= int(tcfg["patience"]):
            reason = "patience"
            break
    if best_epoch == 0:
        best = history[0]["stop_log_loss"]
    return mlp_mod.FitResult(key, candidate, seed, best_state, best_epoch, len(history) - 1, reason, best, history,
                             int(n), int(len(yst)), time.perf_counter() - t0, resumed)


def predict_neural(family: str, model: nn.Module, ids: np.ndarray) -> np.ndarray:
    """(n, 15) float64 probabilities, evaluated once per unique window (eval mode)."""
    cells, _, _, inverse = aggregate_cells(np.asarray(ids, dtype=np.int64))
    if family == "MLP":
        z = mlp_mod.logits_of(model, torch.from_numpy(column_indices(cells)))
    else:
        if (cells[:, -1] == PAD).any() or (cells < 0).any() or (cells >= N_CATEGORIES).any():
            raise HistoryError("invalid LSTM window")
        z = lstm_mod.logits_of(model, torch.from_numpy(cells))
    return softmax64(z.double().numpy())[inverse]


# ============================================================================ fold job
def _fold_paths(art: Path, family: str, feature: str, fold_id: int) -> tuple[Path, Path, Path]:
    d = art / "training" / f"{family}_{feature}"
    return d / "checkpoints" / f"fold{fold_id}", d / f"fold{fold_id}.npz", d / f"fold{fold_id}.json"


def fold_done(art: Path, family: str, feature: str, fold_id: int) -> bool:
    _, npz, js = _fold_paths(art, family, feature, fold_id)
    return npz.exists() and js.exists()


def run_fold(family: str, feature: str, fold_id: int, ids_all: np.ndarray, match_id: np.ndarray, y: np.ndarray,
             folds: list[FoldAssignment], art: Path, log=print) -> dict:
    if family not in ("MLP", "LSTM", "RF"):
        raise ValueError(family)
    window = FEATURES[feature].window
    if ids_all.shape[1] != window:
        raise ValueError("window width mismatch")
    cfg = load_protocol(family)
    ckdir, out_npz, out_json = _fold_paths(art, family, feature, fold_id)
    if out_npz.exists() and out_json.exists():
        log(f"{family}-{feature} fold {fold_id}: already complete")
        return json.loads(out_json.read_text())
    ckdir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    base, n_rep = int(tcfg["seed"]), 1 + int(tcfg["robustness_seeds"])
    cands = cfg["mlp" if family == "MLP" else "lstm" if family == "LSTM" else "random_forest"]["candidates"]
    ident = {"benchmark": "unified_benchmark_audit_v1", "family": family, "feature": feature, "outer_fold": fold_id,
             "ids_sha256": sha256_bytes(np.ascontiguousarray(ids_all, dtype=np.int64).tobytes()),
             "y_sha256": sha256_bytes(np.ascontiguousarray(y, dtype=np.int64).tobytes())}
    f = next(g for g in folds if g.fold_id == fold_id)
    outer_val = set(f.validation_match_ids)
    if set(f.train_match_ids) & outer_val:
        raise LeakageError("match in training and validation")
    inner = [g for g in folds if g.fold_id != fold_id]
    rows = lambda ms: np.flatnonzero(np.isin(match_id, list(ms)))   # noqa: E731
    trace = []

    if family in ("MLP", "LSTM"):
        torch.set_num_threads(int(os.environ.get("UB_THREADS", "1")))
        torch.use_deterministic_algorithms(bool(tcfg["deterministic_algorithms"]))
        if family == "MLP":
            n_input = sum(widths(window))
            X = torch.from_numpy(column_indices(ids_all))
        else:
            n_input = N_CATEGORIES
            X = torch.from_numpy(np.ascontiguousarray(ids_all, dtype=np.int64))
        yt = torch.from_numpy(np.asarray(y, dtype=np.int64))

        def neural_fit(key, train_m, stop_m, cand, seed):
            done = ckdir / f"{key}.done.pt"
            tr, st = rows(train_m), rows(stop_m)
            trace.append({"key": key, "train_matches": sorted(int(m) for m in train_m), "stop_matches": sorted(int(m) for m in stop_m)})
            if set(int(m) for m in train_m) & outer_val or set(int(m) for m in stop_m) & outer_val:
                raise LeakageError(f"{key}: outer-validation match used for fitting")
            if done.exists():
                r = load_checked(done, {**ident, "fit_key": key}, key)["result"]
                if r.seed != seed or r.candidate != cand or r.n_train_rows != len(tr) or r.n_stop_rows != len(st):
                    raise RuntimeError(f"{key}: completed fit does not match its specification")
                log(f"{key}: loaded completed fit (best epoch {r.best_epoch})")
                return r
            log(f"{key}: start ({len(tr)} train rows, {len(st)} stopping rows)")
            inprog = ckdir / f"{key}.inprogress.pt"
            if family == "MLP":
                r = train_fit_mlp(key, n_input, X, yt, tr, st, cand, tcfg, seed, inprog, ident, log=log)
            else:
                r = lstm_mod.train_fit(key, X, yt, tr, st, cand, tcfg, seed, inprog, ident, log=log)
            save_atomic(done, {"identifiers": {**ident, "fit_key": key}, "result": r})
            inprog.unlink(missing_ok=True)
            log(f"{key}: done best epoch {r.best_epoch}/{r.epochs_trained} ({r.stop_reason}) "
                f"stop LL {r.best_stop_log_loss:.6f} in {r.seconds:.0f}s")
            return r

        def model_of(cand, state):
            if family == "MLP":
                return mlp_from_state(n_input, cand, state)
            return lstm_mod.model_from_state(cand, state)
    else:
        shared = cfg["random_forest"]["shared"]
        Xd = np.ascontiguousarray(encode(ids_all)[0], dtype=np.float32)
        n_jobs = int(os.environ.get("UB_THREADS", "1"))
        tol = float(cfg["evaluation"]["probability_tolerance"])

    inner_scores, fits, t_fold = [], [], time.perf_counter()
    inner_ptrue = {}
    scores = []
    for ci, cand in enumerate(cands):
        tc = time.perf_counter()
        nll, cnt, zeros = 0.0, 0, 0
        for held in inner:
            itr = [m for g in inner if g is not held for m in g.validation_match_ids]
            if (set(itr) | set(held.validation_match_ids)) & outer_val:
                raise LeakageError("outer-validation match in an inner set")
            hv = rows(held.validation_match_ids)
            key = f"f{fold_id}_inner{held.fold_id}_{cand['name']}_r0"
            seed = derive_seed(base, fold_id, held.fold_id + 1, ci, 0)
            if family in ("MLP", "LSTM"):
                fit_m, stop_m = stopping_split(itr, float(tcfg["stopping_fraction"]), derive_seed(base, 7, fold_id, held.fold_id + 1))
                r = neural_fit(key, fit_m, stop_m, cand, seed)
                p = predict_neural(family, model_of(cand, r.best_state), ids_all[hv])
                pt = p[np.arange(len(hv)), y[hv]]
                fits.append({"stage": "inner", "held_inner_fold": held.fold_id, "candidate": cand["name"], "seed": seed,
                             "best_epoch": r.best_epoch, "epochs_trained": r.epochs_trained, "stop_reason": r.stop_reason,
                             "best_stop_log_loss": r.best_stop_log_loss, "n_train_rows": r.n_train_rows,
                             "n_stop_rows": r.n_stop_rows, "seconds": r.seconds,
                             "inner_validation_log_loss": float(-np.log(pt).mean())})
            else:
                done = ckdir / f"{key}.done.npz"
                tr = rows(itr)
                trace.append({"key": key, "train_matches": sorted(int(m) for m in itr)})
                if done.exists():
                    pt = np.load(done)["p_true"]
                    meta = json.loads(str(np.load(done)["meta"]))
                    log(f"{key}: loaded completed fit")
                else:
                    t0 = time.perf_counter()
                    model = rf_mod.make_forest(cand, shared, seed, n_jobs)
                    model.fit(Xd[tr], y[tr])
                    p = rf_mod.canonical_proba(model, Xd[hv])
                    rf_mod.check_proba(p, tol)
                    pt = p[np.arange(len(hv)), y[hv]]
                    meta = {"seed": seed, "fit_seconds": time.perf_counter() - t0, "n_train_rows": int(len(tr)),
                            "classes": [int(c) for c in model.classes_],
                            "nodes_mean": float(np.mean([e.tree_.node_count for e in model.estimators_])),
                            "depth_max": int(max(e.tree_.max_depth for e in model.estimators_))}
                    del model
                    tmp = done.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, p_true=pt, meta=json.dumps(meta))
                    os.replace(tmp, done)
                    log(f"{key}: fit {meta['fit_seconds']:.1f}s, zeros {int((pt == 0).sum())}")
                inner_ptrue[(cand["name"], held.fold_id)] = pt
                with np.errstate(divide="ignore"):
                    ll_h = float(-np.log(pt).mean())
                fits.append({"stage": "inner", "held_inner_fold": held.fold_id, "candidate": cand["name"], "seed": seed,
                             "n_train_rows": meta["n_train_rows"], "seconds": meta["fit_seconds"],
                             "nodes_mean": meta["nodes_mean"], "depth_max": meta["depth_max"],
                             "inner_validation_log_loss": ll_h, "inner_validation_true_class_zero_rows": int((pt == 0).sum())})
            with np.errstate(divide="ignore"):
                nll += float(-np.log(pt).sum())
            cnt += len(hv)
            zeros += int((pt == 0).sum())
        scores.append((round(nll / cnt, 12), ci))
        inner_scores.append({"candidate": cand["name"], "candidate_index": ci, "pooled_inner_log_loss": nll / cnt,
                             "inner_true_class_zero_rows": zeros, "inner_validation_rows": cnt,
                             "seconds": time.perf_counter() - tc, **{k: v for k, v in cand.items() if k != "name"}})
        log(f"{family}-{feature} fold {fold_id} candidate {cand['name']}: pooled inner LL {nll / cnt:.6f} (zeros {zeros})")
    best_score, best_ci = min(scores)
    cand = cands[best_ci]
    selection_seconds = time.perf_counter() - t_fold
    log(f"{family}-{feature} fold {fold_id}: selected {cand['name']} (inner LL {best_score})")
    va = rows(f.validation_match_ids)
    probas, refits, t0 = [], [], time.perf_counter()
    for rep in range(n_rep):
        key = f"f{fold_id}_outer_{cand['name']}_r{rep}"
        seed = derive_seed(base, fold_id, 0, best_ci, rep)
        if family in ("MLP", "LSTM"):
            fit_m, stop_m = stopping_split(list(f.train_match_ids), float(tcfg["stopping_fraction"]), derive_seed(base, 7, fold_id, 0))
            r = neural_fit(key, fit_m, stop_m, cand, seed)
            p = predict_neural(family, model_of(cand, r.best_state), ids_all[va])
            refits.append({"replicate": rep, "seed": seed, "best_epoch": r.best_epoch, "epochs_trained": r.epochs_trained,
                           "stop_reason": r.stop_reason, "n_train_rows": r.n_train_rows, "n_stop_rows": r.n_stop_rows,
                           "refit_fit_matches": len(fit_m), "refit_stop_matches": len(stop_m), "seconds": r.seconds})
        else:
            tr = rows(f.train_match_ids)
            trace.append({"key": key, "train_matches": sorted(int(m) for m in f.train_match_ids)})
            done = ckdir / f"{key}.done.npz"
            if done.exists():
                z = np.load(done)
                p, meta = z["proba"], json.loads(str(z["meta"]))
            else:
                ts = time.perf_counter()
                model = rf_mod.make_forest(cand, shared, seed, n_jobs)
                model.fit(Xd[tr], y[tr])
                p = rf_mod.canonical_proba(model, Xd[va])
                meta = {"seed": seed, "fit_seconds": time.perf_counter() - ts, "n_train_rows": int(len(tr)),
                        "nodes_mean": float(np.mean([e.tree_.node_count for e in model.estimators_])),
                        "depth_max": int(max(e.tree_.max_depth for e in model.estimators_))}
                del model
                tmp = done.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, proba=p, meta=json.dumps(meta))
                os.replace(tmp, done)
            rf_mod.check_proba(p, tol)
            refits.append({"replicate": rep, **meta})
        pt = p[np.arange(len(va)), y[va]]
        with np.errstate(divide="ignore"):
            log(f"{family}-{feature} fold {fold_id} refit r{rep}: outer LL {float(-np.log(pt).mean()):.6f} zeros {int((pt == 0).sum())}")
        probas.append(p)
    record = {"family": family, "feature": feature, "fold_id": fold_id, "selected": cand, "selected_index": best_ci,
              "inner_log_loss": best_score, "inner_scores": inner_scores, "fits": fits, "refits": refits,
              "selection_seconds": selection_seconds, "refit_predict_seconds": time.perf_counter() - t0,
              "n_validation_rows": int(len(va)), "identifiers": ident, "protocol_config": PROTOCOL_CONFIGS[family],
              "protocol_config_sha256": sha256_bytes((PROJECT_ROOT / PROTOCOL_CONFIGS[family]).read_bytes()),
              "data_trace": trace, "completed": time.strftime("%Y-%m-%dT%H:%M:%S")}
    extra = {}
    if family == "RF":
        for (cn, h), pt in inner_ptrue.items():
            extra[f"inner_ptrue__{cn}__{h}"] = pt
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, val_index=va, proba=np.stack(probas), **extra)
    os.replace(tmp, out_npz)
    atomic_write_bytes(out_json, json.dumps(record, indent=1, default=str).encode())
    log(f"{family}-{feature} fold {fold_id}: COMPLETE")
    return record
