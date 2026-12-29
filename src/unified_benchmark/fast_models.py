r"""Closed-form / convex model families on windows H1, H2, H5 (all predict over K = 15 classes).

Every model has ``fit(ids, y)`` and ``predict_proba(ids)``; ``ids`` is the (n, w) window
(e_{t-w+1}, ..., e_t) with PAD = 15 before the sequence start. Labels are canonical ids, so
column k is always class k (no label encoder anywhere).

Empirical Frequency  p_k = (N_k + a) / (N + K a), a = 1 (canonical baseline; no input).

Markov Chain (back-off chain of maximum order w; errata 2026-12-28 D6). For context length j = w, w-1, ..., 2 the context is the
suffix (e_{t-j+1}, ..., e_t) of the window; the longest context with at least ``min_count``
training rows is used with additive smoothing

    p(k | ctx) = (C(ctx, k) + a) / (C(ctx) + K a);

otherwise the first-order table p(k | e_t) = (C(e_t, k) + a)/(C(e_t) + K a) is used, and a
current class never seen in training falls back to the frequency table with the same a.
``start_symbol=True`` (primary): <START> is an ordinary context symbol (information-equivalent
to the other families' windows). ``start_symbol=False``: a context containing <START> is
unavailable (the historical ``markov2`` rule, reproduced exactly for verification).

Categorical Naive Bayes. Window positions j = 1..w are categorical features with V_j categories
(15 for e_t, 16 for lags):

    P(y=k | x) ∝ pi_k * prod_j theta_{j, x_j, k},   pi_k = N_k / N,
    theta_{j, v, k} = (N_{j v k} + a) / (N_k + a V_j)        (Lidstone smoothing, a > 0)

identical to ``sklearn.naive_bayes.CategoricalNB(alpha=a, fit_prior=True, min_categories=V)``
(checked in tests). Computed in log space and normalised with log-sum-exp.

Multinomial Logistic Regression. Softmax regression on the one-hot window,
z_k = w_k^T phi(x) + b_k, p = softmax(z), fitted by scikit-learn ``LogisticRegression``
(newton-cholesky, L2 on W only, intercept unpenalised) on count-weighted unique
(window, target) cells; scikit-learn scales the penalty as ||W||^2 / (2 C sum(w)), so the
weighted-cell objective equals the row-level objective exactly.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.sequence_models.event_history import N_CATEGORIES, aggregate_cells, encode

from .registry import K, PAD


def _codes(ids: np.ndarray) -> np.ndarray:
    code = np.zeros(len(ids), dtype=np.int64)
    for j in range(ids.shape[1]):
        code = code * N_CATEGORIES + ids[:, j]
    return code


class Frequency:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, ids, y):
        n = np.bincount(y, minlength=K).astype(float)
        self.p = (n + self.alpha) / (n.sum() + K * self.alpha)
        return self

    def predict_proba(self, ids):
        return np.tile(self.p, (len(ids), 1))


class MarkovBackoff:
    def __init__(self, alpha: float, min_count: int = 20, start_symbol: bool = True):
        self.alpha, self.min_count, self.start_symbol = float(alpha), int(min_count), start_symbol

    def fit(self, ids, y):
        ids = np.asarray(ids, dtype=np.int64)
        self.w = ids.shape[1]
        a = self.alpha
        c1 = np.zeros((K, K))
        np.add.at(c1, (ids[:, -1], y), 1)
        n1 = c1.sum(axis=1, keepdims=True)
        freq = (c1.sum(axis=0) + a) / (c1.sum() + K * a)
        self.t1 = np.where(n1 > 0, (c1 + a) / (n1 + K * a), freq)
        self.levels = {}
        for j in range(2, self.w + 1):
            ctx = ids[:, self.w - j:]
            ok = np.ones(len(ids), bool) if self.start_symbol else ~(ctx == PAD).any(axis=1)
            code = _codes(ctx[ok])
            uc, inv = np.unique(code, return_inverse=True)
            cnt = np.zeros((len(uc), K))
            np.add.at(cnt, (inv, y[ok]), 1)
            tot = cnt.sum(axis=1)
            keep = tot >= self.min_count
            self.levels[j] = (uc[keep], (cnt[keep] + a) / (tot[keep, None] + K * a))
        return self

    def predict_proba(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        p = self.t1[ids[:, -1]].copy()
        self.level_used = np.ones(len(ids), dtype=np.int64)
        done = np.zeros(len(ids), bool)
        for j in range(self.w, 1, -1):                      # longest context first
            uc, tab = self.levels[j]
            if len(uc) == 0:                                # no context of this length reaches min_count
                continue
            ctx = ids[:, self.w - j:]
            code = _codes(ctx)
            pos = np.searchsorted(uc, code)
            hit = (pos < len(uc)) & (uc[np.minimum(pos, len(uc) - 1)] == code) & ~done
            if not self.start_symbol:
                hit &= ~(ctx == PAD).any(axis=1)
            p[hit] = tab[pos[hit]]
            self.level_used[hit] = j
            done |= hit
        return p


class CategoricalNB:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)

    def fit(self, ids, y):
        ids = np.asarray(ids, dtype=np.int64)
        self.w = ids.shape[1]
        nk = np.bincount(y, minlength=K).astype(float)
        if (nk == 0).any():
            raise ValueError("a class is absent from the training labels")
        self.log_prior = np.log(nk / nk.sum())
        self.log_theta = []
        for j in range(self.w):
            v = K if j == self.w - 1 else N_CATEGORIES
            c = np.zeros((v, K))
            np.add.at(c, (ids[:, j], y), 1)
            self.log_theta.append(np.log((c + self.alpha) / (nk + self.alpha * v)))
        return self

    def predict_proba(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        cells, _, _, inverse = aggregate_cells(ids)
        z = np.tile(self.log_prior, (len(cells), 1))
        for j in range(self.w):
            z += self.log_theta[j][cells[:, j]]
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return (p / p.sum(axis=1, keepdims=True))[inverse]


class MLR:
    def __init__(self, C: float, max_iter: int = 500, tol: float = 1e-10):
        self.C, self.max_iter, self.tol = float(C), int(max_iter), float(tol)

    def fit(self, ids, y):
        cx, cy, w, _ = aggregate_cells(np.asarray(ids, dtype=np.int64), np.asarray(y, dtype=np.int64))
        x, _ = encode(cx)
        self.est = LogisticRegression(C=self.C, l1_ratio=0.0, solver="newton-cholesky", max_iter=self.max_iter,
                                      tol=self.tol, fit_intercept=True)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.est.fit(x.astype(np.float64), cy, sample_weight=w)
        if not np.array_equal(self.est.classes_, np.arange(K)):
            raise ValueError("a class is absent from the training labels")
        self.info = {"C": self.C, "n_iter": int(np.max(self.est.n_iter_)), "n_cells": int(len(cy)),
                     "n_rows": float(w.sum()), "n_features": int(x.shape[1]), "seconds": time.perf_counter() - t0,
                     "converged": not any(issubclass(c.category, ConvergenceWarning) for c in caught)
                     and int(np.max(self.est.n_iter_)) < self.max_iter,
                     "coef_shape": list(self.est.coef_.shape)}
        return self

    def predict_proba(self, ids):
        cells, _, _, inverse = aggregate_cells(np.asarray(ids, dtype=np.int64))
        x, _ = encode(cells)
        return self.est.predict_proba(x.astype(np.float64))[inverse]


def make(code: str, value, cfg: dict, start_symbol: bool = True):
    if code == "FREQ":
        return Frequency(cfg["frequency"]["alpha"])
    if code == "MARKOV":
        return MarkovBackoff(value, cfg["markov"]["min_context_count"], start_symbol)
    if code == "NB":
        return CategoricalNB(value)
    if code == "MLR":
        return MLR(value, cfg["mlr"]["max_iter"], cfg["mlr"]["tol"])
    raise ValueError(code)


def grid(code: str, cfg: dict) -> list:
    return {"FREQ": [None], "MARKOV": cfg["markov"]["alpha_grid"], "NB": cfg["naive_bayes"]["alpha_grid"],
            "MLR": cfg["mlr"]["C_grid"]}[code]


def nested_cv(code: str, ids: np.ndarray, y: np.ndarray, match_id: np.ndarray, folds, cfg: dict, log=print,
              start_symbol: bool = True, stop_rule: bool = False) -> tuple[np.ndarray, list[dict]]:
    """Nested leave-one-inner-fold-out selection (pooled strict inner log loss; ties -> earlier
    grid value), refit on the outer-training matches, one prediction of the outer fold.

    ``stop_rule`` (optional, NOT used in this benchmark: every grid was evaluated in full): with
    config ``mlr.grid_stop_after_worse = m`` the ascending C grid would be stopped once m
    consecutive values are worse than the best so far."""
    n = len(y)
    proba = np.full((n, K), np.nan)
    records = []
    gr = grid(code, cfg)
    for f in folds:
        outer_val = set(f.validation_match_ids)
        tr = np.isin(match_id, f.train_match_ids)
        va = np.isin(match_id, f.validation_match_ids)
        inner = [g for g in folds if g.fold_id != f.fold_id]
        scores = {}
        stop_after = int(cfg.get("mlr", {}).get("grid_stop_after_worse", 0)) if code == "MLR" and stop_rule else 0
        if len(gr) > 1:
            worse = 0
            for v in gr:
                if stop_after and worse >= stop_after:
                    break                                   # ascending-C grid stopped (documented rule)
                ll, cnt = 0.0, 0
                for held in inner:
                    itr_m = [m for g in inner if g is not held for m in g.validation_match_ids]
                    if (set(itr_m) | set(held.validation_match_ids)) & outer_val:
                        raise RuntimeError("leakage: outer-validation match in an inner set")
                    itr, iva = np.isin(match_id, itr_m), np.isin(match_id, held.validation_match_ids)
                    p = make(code, v, cfg, start_symbol).fit(ids[itr], y[itr]).predict_proba(ids[iva])
                    with np.errstate(divide="ignore"):
                        ll += float(-np.log(p[np.arange(iva.sum()), y[iva]]).sum())
                    cnt += int(iva.sum())
                scores[v] = ll / cnt
                log(f"{code} fold {f.fold_id}: value {v} pooled inner log loss {scores[v]:.6f}")
                worse = worse + 1 if scores[v] > min(scores.values()) else 0
            evaluated = [v for v in gr if v in scores]
            best = min(evaluated, key=lambda v: (round(scores[v], 12), gr.index(v)))
        else:
            best = gr[0]
        t0 = time.perf_counter()
        model = make(code, best, cfg, start_symbol).fit(ids[tr], y[tr])
        proba[va] = model.predict_proba(ids[va])
        ev_grid = [v for v in gr if v in scores] if scores else gr
        rec = {"fold_id": f.fold_id, "chosen": best, "at_grid_edge": len(gr) > 1 and best in (gr[0], gr[-1]),
               "n_grid_values_evaluated": len(ev_grid), "grid_stopped_early": len(ev_grid) < len(gr),
               "train_rows": int(tr.sum()), "validation_rows": int(va.sum()), "refit_seconds": time.perf_counter() - t0,
               **{f"inner_ll_{v}": s for v, s in scores.items()}}
        if code == "MLR":
            rec.update({f"refit_{k}": v for k, v in model.info.items()})
        if code == "MARKOV":
            rec["share_rows_by_level"] = {int(j): float((model.level_used == j).mean()) for j in np.unique(model.level_used)}
        records.append(rec)
        log(f"{code} fold {f.fold_id}: chosen {best}")
    if np.isnan(proba).any():
        raise RuntimeError("rows without prediction")
    return proba, records
