r"""Model families of experiment 8: XGBoost (primary) and multinomial logistic regression.

Inputs of configuration (w, groups):
  h_t  = one-hot history window of the w most recent canonical events (``event_history.encode``,
         identical to the unified benchmark: e_t over 15 classes, each lag over 16 symbols incl.
         <START>); w = 0 gives no history columns;
  s_t  = the registered spatial feature columns of ``groups`` (``registry.columns_of``).

XGBoost: x_t = [h_t, s_t] as float32; missing spatial values stay NaN and use XGBoost's learned
default directions; categorical zone ids are entered as integer codes. Objective multi:softprob,
15 classes, probabilities in canonical class order; rounds tuned by the pooled inner log loss of
4 lockstep inner boosters (experiment 5's procedure).

MLR: genuine multinomial softmax regression,
    z_k = b_k + w_{k,H}^T h_t + w_{k,S}^T phi(s_t),   P(y = k | h_t, s_t) = exp(z_k) / sum_j exp(z_j),
with scikit-learn's LogisticRegression objective (mean log loss + ||W||^2 / (2 C n); L2 on W,
intercept unpenalised), minimised by ``LBFGSMLR`` (scipy L-BFGS-B; float32 phase + float64
gradient check/polish; verified against sklearn in the tests). phi(s_t) is fitted on the
TRAINING partition only (``SpatialPreprocessor``): per numeric feature a missing indicator (only
if the feature is missing somewhere in the training partition), mean imputation and
standardisation with training statistics; categorical zones are one-hot over their fixed
registered levels. No class weights, no feature selection, no manual weights.

Native-runtime isolation (crash of 2026-12-08 16:28, ``runtime_incident_2026-12-08.md``):
loading torch's bundled libomp together with the Homebrew libomp used by xgboost in ONE process
deadlocks or segfaults (reproduced deterministically). This module therefore never imports
torch, imports xgboost lazily (only the XGBoost worker loads it) and the MLR solver uses only
numpy/scipy (Accelerate BLAS, no OpenMP). ``assert_runtime_isolation`` enforces this at run time.
"""

from __future__ import annotations

import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from src.sequence_models.event_history import encode

from .registry import CATEGORICAL

K = 15
CATEGORICAL_LEVELS = {"actor_pitch_third": 3, "actor_pitch_zone": 9}


def softmax64(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def history_onehot(ids: np.ndarray) -> np.ndarray:
    if ids.shape[1] == 0:
        return np.zeros((len(ids), 0), dtype=np.float32)
    x, _ = encode(np.asarray(ids, dtype=np.int64))
    return np.asarray(x, dtype=np.float32)


# ============================================================================ MLR preprocessing
@dataclass
class SpatialPreprocessor:
    """Training-partition-only transformation of the spatial columns for MLR."""
    columns: list[str]
    numeric: list[str] = field(default_factory=list)
    indicator: list[str] = field(default_factory=list)
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    fitted_rows: int = 0

    def fit(self, S: np.ndarray) -> "SpatialPreprocessor":
        S = np.asarray(S, dtype=np.float64)
        self.fitted_rows = len(S)
        self.numeric = [c for c in self.columns if c not in CATEGORICAL]
        idx = [self.columns.index(c) for c in self.numeric]
        N = S[:, idx]
        miss = np.isnan(N)
        self.indicator = [c for j, c in enumerate(self.numeric) if 0 < miss[:, j].sum() < len(N)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mean = np.nanmean(N, axis=0)
            self.std = np.nanstd(N, axis=0)
        all_missing = ~np.isfinite(self.mean)
        self.mean[all_missing] = 0.0
        self.std[~np.isfinite(self.std) | (self.std < 1e-12)] = 1.0      # constant column: centred only
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=np.float64)
        idx = [self.columns.index(c) for c in self.numeric]
        N = S[:, idx]
        miss = np.isnan(N)
        Z = (np.where(miss, self.mean, N) - self.mean) / self.std         # imputed value -> 0 after scaling
        parts = [Z]
        if self.indicator:
            parts.append(miss[:, [self.numeric.index(c) for c in self.indicator]].astype(np.float64))
        for c in self.columns:
            if c in CATEGORICAL:
                v = S[:, self.columns.index(c)]
                L = CATEGORICAL_LEVELS[c]
                if np.isnan(v).any() or ((v < 0) | (v >= L)).any():
                    raise ValueError(f"{c}: value outside its registered levels")
                parts.append(np.eye(L)[v.astype(np.int64)])
        return np.hstack(parts) if parts else np.zeros((len(S), 0))

    def output_names(self) -> list[str]:
        names = [f"z({c})" for c in self.numeric] + [f"missing({c})" for c in self.indicator]
        for c in self.columns:
            if c in CATEGORICAL:
                names += [f"{c}={v}" for v in range(CATEGORICAL_LEVELS[c])]
        return names


def mlr_design(H: np.ndarray, S: np.ndarray, pre: SpatialPreprocessor | None) -> np.ndarray:
    parts = [history_onehot(H).astype(np.float64)]
    if pre is not None:
        parts.append(pre.transform(S))
    return np.hstack(parts)


def mlr_objective_and_gradient64(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float) -> tuple[float, np.ndarray]:
    """float64 objective of sklearn's multinomial LogisticRegression,
    F(W, b) = (1/n) sum_i [logsumexp(z_i) - z_{i, y_i}] + ||W||^2 / (2 C n),  z = X W + b,
    and its gradient (theta = [vec(W) (p x K, row-major), b])."""
    n, p = X.shape
    W = theta[: p * K].reshape(p, K)
    b = theta[p * K:]
    Z = X @ W + b
    m = Z.max(axis=1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(Z - m).sum(axis=1)))
    f = float((lse - Z[np.arange(n), y]).mean() + (W * W).sum() / (2 * C * n))
    P = np.exp(Z - lse[:, None])
    P[np.arange(n), y] -= 1.0
    gW = X.T @ P / n + W / (C * n)
    gb = P.mean(axis=0)
    return f, np.concatenate([gW.ravel(), gb])


def _objective32(theta: np.ndarray, X32: np.ndarray, y: np.ndarray, C: float, rows: np.ndarray) -> tuple[float, np.ndarray]:
    """float32 evaluation of the same objective (BLAS sgemm); gradient returned in float64."""
    n, p = X32.shape
    W = theta[: p * K].reshape(p, K).astype(np.float32)
    b = theta[p * K:].astype(np.float32)
    Z = X32 @ W
    Z += b
    m = Z.max(axis=1, keepdims=True)
    Z -= m
    np.exp(Z, out=Z)
    s = Z.sum(axis=1, keepdims=True, dtype=np.float64)
    nll = float(np.mean(np.log(s[:, 0]) - np.log(Z[rows, y].astype(np.float64))))
    Z /= s.astype(np.float32)
    Z[rows, y] -= 1.0
    W64 = theta[: p * K].reshape(p, K)
    gW = (X32.T @ Z).astype(np.float64) / n + W64 / (C * n)
    gb = Z.sum(axis=0, dtype=np.float64) / n
    return nll + float((W64 * W64).sum()) / (2 * C * n), np.concatenate([gW.ravel(), gb])


def mlr_hessian64(theta: np.ndarray, X: np.ndarray, C: float, chunk: int = 65536, gemm_dtype=np.float64) -> np.ndarray:
    r"""Exact Hessian of ``mlr_objective_and_gradient64`` in the same parameter order.

    With X_a = [X, 1] and W_a = [W; b] (so theta = vec(W_a), row-major), the mean-NLL Hessian is
    H[(j,k),(j',l)] = (1/n) sum_i x_aij x_aij' p_ik (delta_kl - p_il); the L2 term adds 1/(C n) on
    every non-intercept coordinate. H is positive semi-definite with exactly one null direction
    (a common shift of the intercepts), along which the gradient is identically zero.
    ``gemm_dtype=np.float32`` forms the per-chunk products in single precision (accumulated in float64):
    an approximate Hessian for the Newton direction only - the objective, gradient and convergence test
    stay exact float64, so the optimum and the criterion are unchanged."""
    n, p = X.shape
    d = p + 1
    Wa = theta.reshape(d, K)
    H = np.zeros((d, K, d, K))
    for s in range(0, n, chunk):
        Xa = np.hstack([X[s:s + chunk], np.ones((min(chunk, n - s), 1))])
        P = softmax64(Xa @ Wa)
        Xg, Pg = Xa.astype(gemm_dtype, copy=False), P.astype(gemm_dtype, copy=False)
        for k in range(K):
            Bk = Xg * Pg[:, k:k + 1]
            H[:, k, :, k] += Bk.T @ Xg
            for l in range(k, K):
                A = ((Bk * Pg[:, l:l + 1]).T @ Xg).astype(np.float64)
                H[:, k, :, l] -= A
                if l != k:
                    H[:, l, :, k] -= A.T
    H = H.reshape(d * K, d * K) / n
    H[np.arange(p * K), np.arange(p * K)] += 1.0 / (C * n)
    return 0.5 * (H + H.T)


def newton_polish(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float, gtol: float,
                  max_iter: int = 50, log=None, gemm_dtype=np.float64) -> tuple[np.ndarray, float, np.ndarray, int]:
    r"""Damped exact Newton on the (strictly convex in W) multinomial objective. The step solves
    H s = -g by an eigendecomposition restricted to eigenvalues > 1e-12 * max eigenvalue (the
    intercept-shift null direction is excluded, which leaves every probability unchanged);
    Armijo backtracking guarantees monotone decrease. Stops when max|g| <= gtol."""
    from scipy.linalg import eigh
    f, g = mlr_objective_and_gradient64(theta, X, y, C)
    it = 0
    while np.abs(g).max() > gtol and it < max_iter:
        H = mlr_hessian64(theta, X, C, gemm_dtype=gemm_dtype)
        lam, V = eigh(H)
        keep = lam > 1e-12 * lam.max()
        step = -(V[:, keep] @ ((V[:, keep].T @ g) / lam[keep]))
        slope = float(g @ step)
        t = 1.0
        while True:
            f_new, g_new = mlr_objective_and_gradient64(theta + t * step, X, y, C)
            if f_new <= f + 1e-4 * t * slope or t < 1e-10:
                break
            t *= 0.5
        if f_new > f:                      # no decrease possible in float64: stop (recorded)
            break
        theta, f, g = theta + t * step, f_new, g_new
        it += 1
        if log:
            log(f"    newton {it}: F={f:.12f} max|g|={np.abs(g).max():.2e} step={t:g}")
    return theta, f, g, it


class LBFGSMLR:
    r"""Exact multinomial softmax regression with scikit-learn's objective,

        F(W, b) = (1/n) sum_i [logsumexp(z_i) - z_{i, y_i}] + ||W||^2 / (2 C n),   z_i = W^T x_i + b,

    minimised by scipy L-BFGS-B (full batch). Phase 1 evaluates F in float32 (BLAS sgemm; fast);
    phase 2 checks the gradient in float64 (``mlr_objective_and_gradient64``, independent code)
    and, if its max-abs value exceeds ``gtol64``, continues L-BFGS-B in float64 until it holds.
    A fit counts as converged only if the float64 criterion holds (recorded; never silently
    accepted). F is strictly convex in W (L2 term); the intercept b is identified only up to a common
    additive constant (softmax is shift-invariant and b is unpenalised, exactly as in sklearn),
    which changes neither the objective nor any probability. Warm starts (``init``) therefore
    change the optimisation path, not the fitted probabilities."""

    def __init__(self, C: float, max_iter32: int = 3000, max_iter64: int = 3000, gtol64: float = 1e-6,
                 polish: str = "lbfgs", gtol32: float | None = None, hessian_float32: bool = False):
        """``polish="lbfgs"``: float64 L-BFGS-B phase (original solver). ``polish="newton"``: exact
        damped Newton phase (``newton_polish``; amendment 2026-12-08 21:00, computational - same
        objective, same convergence criterion, reached in a few iterations). ``gtol32`` (default
        gtol64/4) is the float32 L-BFGS-B stopping tolerance."""
        self.C, self.max_iter32, self.max_iter64, self.gtol64 = float(C), int(max_iter32), int(max_iter64), float(gtol64)
        if polish not in ("lbfgs", "newton"):
            raise ValueError(polish)
        self.polish = polish
        self.hessian_float32 = bool(hessian_float32)
        self.gtol32 = self.gtol64 / 4 if gtol32 is None else float(gtol32)
        self.coef_ = self.intercept_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, init: tuple[np.ndarray, np.ndarray] | None = None,
            X32: np.ndarray | None = None) -> dict:
        from scipy.optimize import minimize
        t0 = time.perf_counter()
        y = np.asarray(y, dtype=np.int64)
        if not np.array_equal(np.unique(y), np.arange(K)):
            raise ValueError("a class is absent from the training labels")
        n, p = X.shape
        X64 = np.asarray(X, dtype=np.float64)
        X32 = np.ascontiguousarray(X64, dtype=np.float32) if X32 is None else X32
        rows = np.arange(n)
        theta = np.zeros(p * K + K) if init is None else np.concatenate([init[0].T.ravel(), init[1]])
        r1 = minimize(_objective32, theta, args=(X32, y, self.C, rows), jac=True, method="L-BFGS-B",
                      options={"maxiter": self.max_iter32, "gtol": self.gtol32, "ftol": 1e-15, "maxcor": 30})
        theta = r1.x
        f, g = mlr_objective_and_gradient64(theta, X64, y, self.C)
        g32 = float(np.abs(g).max())
        n64 = 0
        if g32 > self.gtol64 and self.polish == "newton":
            theta, f, g, n64 = newton_polish(theta, X64, y, self.C, self.gtol64 / 4, max_iter=50,
                                             gemm_dtype=np.float32 if self.hessian_float32 else np.float64)
        elif g32 > self.gtol64:
            r2 = minimize(mlr_objective_and_gradient64, theta, args=(X64, y, self.C), jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter64, "gtol": self.gtol64 / 4, "ftol": 1e-16, "maxcor": 30})
            theta, n64 = r2.x, int(r2.nit)
            f, g = mlr_objective_and_gradient64(theta, X64, y, self.C)
        self.coef_ = theta[: p * K].reshape(p, K).T.copy()          # (K, p) as in sklearn
        self.intercept_ = theta[p * K:].copy()
        gmax = float(np.abs(g).max())
        self.info = {"C": self.C, "n_rows": n, "n_features": p, "n_iter_float32": int(r1.nit),
                     "float32_message": str(r1.message), "max_abs_gradient_after_float32": g32, "n_iter_float64": n64,
                     "polish": self.polish, "gtol_float32": self.gtol32, "hessian_float32": self.hessian_float32,
                     "objective": f, "max_abs_gradient": gmax, "converged": bool(gmax <= self.gtol64),
                     "warm_start": init is not None, "seconds": time.perf_counter() - t0}
        return self.info

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax64(np.asarray(X, dtype=np.float64) @ self.coef_.T + self.intercept_)


# ============================================================================ XGBoost
def xgb_params(fixed: dict, candidate: dict, nthread: int, seed: int) -> dict:
    p = {"objective": "multi:softprob", "num_class": K, "tree_method": "hist", "eval_metric": "mlogloss",
         "nthread": int(nthread), "seed": int(seed), "verbosity": 0, **fixed, **candidate}
    if p["objective"] != "multi:softprob" or p["num_class"] != K:
        raise ValueError("multi:softprob over the 15 canonical classes required")
    return p


def xgb_design(H: np.ndarray, S: np.ndarray | None) -> np.ndarray:
    parts = [history_onehot(H)]
    if S is not None and S.shape[1]:
        parts.append(np.asarray(S, dtype=np.float32))
    return np.hstack(parts)


def lockstep_curve(params: dict, inner: list, max_rounds: int, patience: int,
                   log=None, every: int = 100, min_delta: float = 0.0) -> np.ndarray:
    """Pooled inner-validation log loss after rounds 1, 2, ... (experiment 5's procedure): the
    inner boosters are trained in lockstep, stop after ``patience`` rounds without an improvement of
    more than ``min_delta`` over the reference value (min_delta = 0 reproduces experiment 5's rule).
    The caller selects argmin(curve) over all trained rounds."""
    import xgboost as xgb

    boosters = [xgb.Booster(params, [dtr, dva]) for dtr, dva, _ in inner]
    n_total = sum(n for _, _, n in inner)
    curve, best, since = [], np.inf, 0
    t0 = time.perf_counter()
    for it in range(max_rounds):
        pooled = 0.0
        for b, (dtr, dva, n) in zip(boosters, inner):
            b.update(dtr, it)
            pooled += float(b.eval(dva, "v", it).rsplit(":", 1)[1]) * n
        curve.append(pooled / n_total)
        if curve[-1] < best - max(min_delta, 1e-12):
            best, since = curve[-1], 0
        else:
            since += 1
            if since >= patience:
                break
        if log and (it + 1) % every == 0:
            log(f"    round {it + 1}: pooled inner LL {curve[-1]:.6f} (best {best:.6f}), {time.perf_counter() - t0:.0f}s")
    return np.asarray(curve)


def xgb_predict_proba(booster, X: np.ndarray) -> np.ndarray:
    """Probabilities recomputed in float64 from the booster's margins (softmax64)."""
    import xgboost as xgb

    z = booster.predict(xgb.DMatrix(X, nthread=booster_nthread(booster)), output_margin=True)
    return softmax64(z.reshape(len(X), K))


def booster_nthread(booster) -> int:
    try:
        import json
        return int(json.loads(booster.save_config())["learner"]["generic_param"]["nthread"])
    except Exception:  # pragma: no cover
        return 1


# ============================================================================ runtime isolation
def loaded_openmp_runtimes() -> list[str]:
    """File paths of the OpenMP runtimes loaded in this process (threadpoolctl)."""
    from threadpoolctl import threadpool_info
    return [i["filepath"] for i in threadpool_info() if i.get("user_api") == "openmp"]


def assert_runtime_isolation(family: str) -> dict:
    """Refuse to train if torch is loaded (its libomp conflicts with xgboost's), or if the MLR
    worker has loaded xgboost. Returns a record for the run log / reproducibility manifest."""
    if "torch" in sys.modules:
        raise RuntimeError("torch is loaded in an experiment-8 training process (duplicate OpenMP runtime hazard)")
    if family == "MLR" and "xgboost" in sys.modules:
        raise RuntimeError("the MLR worker must not load xgboost (isolated subprocess per model family)")
    runtimes = loaded_openmp_runtimes()
    if any("torch" in r for r in runtimes):
        raise RuntimeError(f"torch OpenMP runtime loaded: {runtimes}")
    return {"family": family, "torch_loaded": False, "xgboost_loaded": "xgboost" in sys.modules,
            "openmp_runtimes": runtimes}
