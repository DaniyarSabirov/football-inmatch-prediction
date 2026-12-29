r"""Centralized evaluation for the unified benchmark (one implementation for every model).

Inputs: integer labels :math:`y_i \in \{0,\dots,K-1\}` and a probability matrix
:math:`P = (p_{ik}) \in [0,1]^{N\times K}` whose column k is canonical class id k.

Probability metrics (computed from P only)
- strict mean NLL (log loss), natural log:
  :math:`\mathrm{NLL} = -\frac1N\sum_i \log p_{i,y_i}`; :math:`+\infty` if some :math:`p_{i,y_i}=0`.
- strict total conditional predictive log-likelihood :math:`\ell = \sum_i \log p_{i,y_i} = -N\cdot\mathrm{NLL}`.
- clipped NLL (descriptive sensitivity, the scikit-learn 1.9 ``log_loss`` convention):
  :math:`-\frac1N\sum_i \log \min(\max(p_{i,y_i},\varepsilon), 1-\varepsilon)`, default
  :math:`\varepsilon` = float64 machine epsilon; no renormalisation (``clip_renormalize`` gives
  the renormalised variant).
- multiclass Brier score, UNSCALED (range [0, 2]):
  :math:`\frac1N\sum_i\sum_k (p_{ik}-\mathbf 1[y_i=k])^2`; ``brier_scaled`` = Brier / K is reported
  separately and never mixed with the unscaled value.

Decision metrics (from :math:`\hat y_i = \arg\max_k p_{ik}`; ties -> smallest class id, the
``numpy.argmax`` rule): accuracy, per-class precision/recall/F1 with 0 for 0/0
(scikit-learn ``zero_division=0``), macro-F1 over the fixed 15-class universe, weighted-F1
with weights :math:`N_k/N`.

Ranking metric: one-vs-rest average precision of class k with score :math:`p_{ik}`,
:math:`\mathrm{AP}=\sum_n (R_n-R_{n-1})P_n` over the distinct score thresholds in decreasing
order (tied scores form one threshold) -- ``sklearn.metrics.average_precision_score``; it is
not the trapezoidal area under the PR curve.

Uncertainty: match-level (cluster) bootstrap from per-match sufficient statistics; a strict
replicate is :math:`+\infty` exactly when it draws a match containing a zero true-class
probability (handled explicitly; never 0 * inf).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .registry import CLASSES, K, SHOT

EPS64 = float(np.finfo(np.float64).eps)


class InvalidProbabilities(ValueError):
    pass


def check_probabilities(p: np.ndarray, tol: float = 1e-9) -> dict:
    """Validate shape / finiteness / non-negativity / normalisation; return diagnostics."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != K:
        raise InvalidProbabilities(f"shape {p.shape}, expected (n, {K})")
    if not np.isfinite(p).all():
        raise InvalidProbabilities("non-finite probability")
    if (p < 0).any():
        raise InvalidProbabilities("negative probability")
    dev = float(np.abs(p.sum(axis=1) - 1.0).max()) if len(p) else 0.0
    if dev > tol:
        raise InvalidProbabilities(f"rows do not sum to 1 (max deviation {dev:.3g})")
    pos = p[p > 0]
    return {"max_row_sum_deviation": dev, "n_zero_entries": int((p == 0).sum()),
            "min_positive_probability": float(pos.min()) if pos.size else float("nan")}


def true_class_probability(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64)[np.arange(len(y)), np.asarray(y, dtype=np.int64)]


def nll_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return -np.log(true_class_probability(y, p))


def clipped_nll_rows(y: np.ndarray, p: np.ndarray, eps: float = EPS64) -> np.ndarray:
    return -np.log(np.clip(true_class_probability(y, p), eps, 1.0 - eps))


def clip_renormalize(p: np.ndarray, eps: float) -> np.ndarray:
    """q_ik = max(p_ik, eps) / sum_j max(p_ij, eps): a proper distribution with q_ik >= eps / (1 + K eps)."""
    q = np.maximum(np.asarray(p, dtype=np.float64), eps)
    return q / q.sum(axis=1, keepdims=True)


def brier_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return (p ** 2).sum(axis=1) - 2.0 * true_class_probability(y, p) + 1.0


def argmax_decisions(p: np.ndarray) -> np.ndarray:
    return np.asarray(p).argmax(axis=1)


def confusion(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(y) * K + np.asarray(d), minlength=K * K).reshape(K, K).astype(np.float64)


def per_class_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    d = argmax_decisions(p)
    cm = confusion(y, d)
    tp, support, pred = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred > 0, tp / pred, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    ap = [float(average_precision_score(np.asarray(y) == k, p[:, k])) if (np.asarray(y) == k).any() else np.nan for k in range(K)]
    return pd.DataFrame({"class_id": np.arange(K), "class": list(CLASSES), "support": support.astype(int),
                         "n_predicted": pred.astype(int), "true_positives": tp.astype(int), "precision": precision,
                         "precision_defined": pred > 0, "recall": recall, "f1": f1, "average_precision": ap,
                         "prevalence": support / len(y), "mean_predicted_probability": np.asarray(p).mean(axis=0)})


def evaluate(y: np.ndarray, p: np.ndarray, eps: float = EPS64, tol: float = 1e-9) -> tuple[dict, pd.DataFrame]:
    """All headline metrics (dict) and the per-class table."""
    y = np.asarray(y, dtype=np.int64)
    diag = check_probabilities(p, tol)
    n = len(y)
    nll = nll_rows(y, p)
    cnll = clipped_nll_rows(y, p, eps)
    pc = per_class_table(y, p)
    support = pc["support"].to_numpy()
    out = {
        "n_rows": n, "log_base": "e",
        "strict_nll": float(nll.mean()), "strict_total_loglik": float(-nll.sum()),
        "n_true_class_zero": int((true_class_probability(y, p) == 0).sum()),
        "clipped_nll": float(cnll.mean()), "clipped_total_loglik": float(-cnll.sum()), "clip_epsilon": eps,
        "brier": float(brier_rows(y, p).mean()), "brier_scaled_by_K": float(brier_rows(y, p).mean() / K),
        "accuracy": float((argmax_decisions(p) == y).mean()),
        "macro_f1": float(pc["f1"].mean()), "weighted_f1": float((pc["f1"] * support).sum() / n),
        "shot_ap": float(pc.at[SHOT, "average_precision"]), "shot_prevalence": float(pc.at[SHOT, "prevalence"]),
        "shot_recall": float(pc.at[SHOT, "recall"]), "shot_precision": float(pc.at[SHOT, "precision"]),
        "shot_precision_defined": bool(pc.at[SHOT, "precision_defined"]),
        "n_classes_predicted": int((pc["n_predicted"] > 0).sum()), "macro_ap": float(np.nanmean(pc["average_precision"])),
        **diag,
    }
    return out, pc


# ------------------------------------------------------------------ cluster bootstrap
def per_match(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict:
    """Per-match sufficient statistics (finite NLL part, zero counts, Brier sums, counts, confusion)."""
    matches, idx = np.unique(groups, return_inverse=True)
    nll = nll_rows(y, p)
    zero = ~np.isfinite(nll)
    m = len(matches)
    d = argmax_decisions(p)
    cm = np.bincount((idx * K + y) * K + d, minlength=m * K * K).reshape(m, K, K).astype(np.float64)
    return {"matches": matches, "nll_finite": np.bincount(idx, weights=np.where(zero, 0.0, nll), minlength=m),
            "n_zero": np.bincount(idx, weights=zero.astype(float), minlength=m),
            "clipped": np.bincount(idx, weights=clipped_nll_rows(y, p), minlength=m),
            "brier": np.bincount(idx, weights=brier_rows(y, p), minlength=m),
            "n": np.bincount(idx, minlength=m).astype(np.float64), "cm": cm}


def multiplicities(n_matches: int, n_rep: int, seed: int) -> np.ndarray:
    """Same draws as ``evaluation_v2.bootstrap_multiplicities`` (seed 7 in all canonical runs)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_matches, n_matches), minlength=n_matches)
                     for _ in range(n_rep)]).astype(np.float64)


def replicate_metrics(s: dict, mult: np.ndarray) -> dict[str, np.ndarray]:
    n = mult @ s["n"]
    strict = (mult @ s["nll_finite"]) / n
    strict = np.where((mult @ s["n_zero"]) > 0, np.inf, strict)
    cm = np.tensordot(mult, s["cm"], axes=(1, 0))
    tp = np.diagonal(cm, axis1=1, axis2=2)
    sup, pred = cm.sum(axis=2), cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(pred > 0, tp / pred, 0.0)
        rec = np.where(sup > 0, tp / sup, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return {"strict_nll": strict, "clipped_nll": (mult @ s["clipped"]) / n, "brier": (mult @ s["brier"]) / n,
            "accuracy": tp.sum(axis=1) / n, "macro_f1": f1.mean(axis=1), "weighted_f1": (f1 * sup).sum(axis=1) / n}


def percentile_interval(r: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval with numpy 'linear' interpolation, extended to the extended reals: +/-inf
    replicates are order statistics, and an endpoint whose interpolation involves an infinite order statistic
    takes that infinite value (-inf below, +inf above; -inf and +inf together give NaN).

    Correction 2026-12-28 (experiment 11, docs/errata_2026-12-28.md E1): the original version returned +inf
    whenever the UPPER interpolation neighbour was non-finite, including -inf, so an interval with a -inf lower
    endpoint was reported as (+inf, x). For finite replicates the result is unchanged (regression-tested)."""
    r = np.sort(np.asarray(r, dtype=np.float64))
    if np.isnan(r).any():
        raise ValueError("NaN replicate: undefined differences must be removed before the interval")
    a = (1 - level) / 2
    out = []
    for q in (a, 1 - a):
        h = (len(r) - 1) * q
        lo, hi = int(np.floor(h)), int(np.ceil(h))
        x0, x1 = r[lo], r[hi]
        if np.isfinite(x0) and np.isfinite(x1):
            out.append(float(x0 + (h - lo) * (x1 - x0)))
        elif x0 == x1:
            out.append(float(x0))
        elif x0 == -np.inf and x1 == np.inf:
            out.append(float("nan"))
        elif x0 == -np.inf:                     # x1 finite (or -inf, caught above)
            out.append(float("-inf"))
        else:                                   # x0 finite, x1 == +inf (as in the original version)
            out.append(float("inf"))
    return out[0], out[1]


def ci_excludes_zero(lo: float, hi: float) -> bool:
    """True iff the interval [lo, hi] lies strictly on one side of 0 (infinite endpoints allowed; NaN -> False)."""
    return bool((lo > 0) or (hi < 0))
