r"""Random forest of experiment 9 (scikit-learn only; never imported together with torch or xgboost).

Input x_t = [one-hot(H_w); s_t] (float32). Missing spatial values stay NaN and use scikit-learn's native
missing-value support of the tree splitter (>= 1.4; the same "learned default direction" idea as XGBoost).

Forest: experiment-7 candidate C (200 trees, unlimited depth, min_samples_leaf 20, max_features sqrt,
bootstrap). It is grown as ``chunks`` independent forests of 200/chunks trees (independent derived seeds)
whose class-probability averages are averaged; since a forest's probability is the plain mean of its trees'
leaf-frequency vectors, this is exactly a 200-tree forest (not bit-identical to one ``random_state``). Each
chunk is discarded after predicting, which bounds memory on the 8 GB machine.

Variants from the SAME fitted trees:
- ``RF-orig``: p_RF, the unsmoothed tree average (may contain exact zeros -> strict log loss +inf);
- ``RF-mix`` : p = (1 - lambda) p_RF + lambda pi, pi_k = (N_k + 1)/(N + K) on the outer-training rows,
  lambda chosen from the registered grid by the strict out-of-bag log loss of the outer-training rows
  (OOB probabilities accumulated over all 200 trees exactly as scikit-learn's ``_compute_oob_predictions``;
  ties -> smaller lambda). The outer-validation labels are never used.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_unsampled_indices

K = 15


def rf_design(H_onehot: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.hstack([np.asarray(H_onehot, np.float32), np.asarray(S, np.float32)]) if S.shape[1] else \
        np.asarray(H_onehot, np.float32)


def forest_sum_proba(forests, X: np.ndarray) -> np.ndarray:
    """sum_t p_t(X) over all trees in fixed order (as in fit_predict_forest), then normalised mean."""
    pv = np.zeros((len(X), K))
    n = 0
    for f in forests:
        for est in f.estimators_:
            pv += est.predict_proba(X)
            n += 1
    pv /= n
    return pv / pv.sum(axis=1, keepdims=True)


def canonical_proba(forest, X: np.ndarray) -> np.ndarray:
    p = forest.predict_proba(X)
    if not np.array_equal(forest.classes_, np.arange(K)):
        full = np.zeros((len(X), K))
        full[:, forest.classes_.astype(int)] = p
        return full
    return p


def fit_predict_forest(X: np.ndarray, y: np.ndarray, Xv: np.ndarray, candidate: dict, seeds: list[int], n_jobs: int,
                       log=None, keep_models: bool = False) -> dict:
    """Grow len(seeds) chunk forests; return validation p_RF, OOB p and diagnostics (and the forests if
    ``keep_models``; used only by the interpretability script - training behaviour is unchanged)."""
    n = len(y)
    n_trees = int(candidate["n_estimators"])
    per = n_trees // len(seeds)
    if per * len(seeds) != n_trees:
        raise ValueError("n_estimators must be divisible by the number of chunks")
    pv = np.zeros((len(Xv), K))
    oob_sum = np.zeros((n, K))
    oob_cnt = np.zeros(n, dtype=np.int64)
    leaves, depth, t_fit = [], [], 0.0
    kept = []
    for c, seed in enumerate(seeds):
        t0 = time.perf_counter()
        f = RandomForestClassifier(n_estimators=per, max_depth=candidate["max_depth"],
                                   min_samples_leaf=int(candidate["min_samples_leaf"]),
                                   max_features=candidate["max_features"], bootstrap=True, n_jobs=n_jobs,
                                   random_state=int(seed))
        f.fit(X, y)
        t_fit += time.perf_counter() - t0
        if not np.array_equal(f.classes_, np.arange(K)):
            raise ValueError("a class is absent from the training labels")
        for est in f.estimators_:                      # fixed tree order: bitwise independent of n_jobs
            pv += est.predict_proba(Xv)                # (sklearn's threaded accumulation is order-dependent)
        for est in f.estimators_:
            un = _generate_unsampled_indices(est.random_state, n, f._n_samples_bootstrap, f._sample_weight)
            oob_sum[un] += est.predict_proba(X[un])
            oob_cnt[un] += 1
            leaves.append(int(est.get_n_leaves()))
            depth.append(int(est.get_depth()))
        if log:
            log(f"    chunk {c + 1}/{len(seeds)}: {per} trees ({time.perf_counter() - t0:.0f}s)")
        if keep_models:
            kept.append(f)
        del f
    pv /= n_trees
    pv /= pv.sum(axis=1, keepdims=True)                   # exact up to float rounding
    has_oob = oob_cnt > 0
    p_oob = np.zeros_like(oob_sum)
    p_oob[has_oob] = oob_sum[has_oob] / oob_cnt[has_oob, None]
    return {"p_val": pv, "p_oob": p_oob, "has_oob": has_oob, "oob_count_min": int(oob_cnt.min()),
            "mean_leaves": float(np.mean(leaves)), "max_depth_reached": int(np.max(depth)), "fit_seconds": t_fit,
            **({"forests": kept} if keep_models else {})}


def class_prior(y: np.ndarray) -> np.ndarray:
    n = np.bincount(y, minlength=K).astype(float)
    return (n + 1.0) / (n.sum() + K)


def select_lambda(p_oob: np.ndarray, y: np.ndarray, pi: np.ndarray, grid: list[float]) -> tuple[float, dict]:
    pt = p_oob[np.arange(len(y)), y]
    scores = {}
    for lam in grid:
        q = (1 - lam) * pt + lam * pi[y]
        with np.errstate(divide="ignore"):
            scores[float(lam)] = float(-np.log(q).mean())
    best = min(grid, key=lambda lam: (round(scores[float(lam)], 12), lam))
    with np.errstate(divide="ignore"):
        scores["unsmoothed"] = float(-np.log(pt).mean())
    return float(best), scores


def mix(p: np.ndarray, pi: np.ndarray, lam: float) -> np.ndarray:
    q = (1 - lam) * p + lam * pi[None, :]
    return q / q.sum(axis=1, keepdims=True)


__all__ = ["rf_design", "fit_predict_forest", "forest_sum_proba", "class_prior", "select_lambda", "mix", "canonical_proba"]
