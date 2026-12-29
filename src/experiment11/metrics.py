"""Experiment 11: independent implementation of the probabilistic and decision metrics.

Written from the definitions (not from the project's evaluators) so that it can cross-check them. Conventions
(stated once, used everywhere in experiment 11):

* ``P`` is an (n, K) array of probabilities, rows sum to 1; ``y`` are 0-based class ids (c = id + 1 in the maths).
* Log loss is the mean of -ln p_{i,y_i} in nats per row, pooled over rows (not a mean of fold means).
  - strict: +inf as soon as one p_{i,y_i} = 0 (the count of such rows is reported separately);
  - clipped: p_{i,y_i} replaced by max(p_{i,y_i}, eps) with eps = 1e-15, no renormalisation.
* Brier score (multiclass, unscaled): mean_i sum_c (p_ic - 1[y_i = c])^2, range [0, 2].
  - output-class component B_c = mean_i (p_ic - 1[y_i = c])^2; sum_c B_c = Brier (decomposition by output column);
  - target-conditional Brier BS|y=c = mean_{i: y_i = c} sum_k (p_ik - 1[k = c])^2 (a different quantity:
    the squared error of the whole vector on the rows whose actual class is c).
* Argmax decisions break ties toward the smaller class id (numpy argmax).
* Precision of a never-predicted class is undefined; it is reported as NaN and counts as 0 in macro-F1
  (the F1 of a class with support > 0 and no predictions is 0). Macro averages run over all K classes.
* Average precision (AP) follows the step-function definition sum_n (R_n - R_{n-1}) P_n over distinct score
  thresholds (identical to scikit-learn's ``average_precision_score``; verified in the tests).
* Top-label ECE: 15 equal-width bins on the max probability, right-closed (a, b], first bin [0, 1/15];
  classwise ECE: same binning on p_ic against 1[y_i = c], per class.
"""
from __future__ import annotations

import numpy as np

EPS_CLIP = 1e-15


def true_prob(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return P[np.arange(len(y)), y]


def log_loss(P: np.ndarray, y: np.ndarray) -> dict:
    pt = true_prob(P, y)
    nz = int((pt == 0).sum())
    with np.errstate(divide="ignore"):
        strict = float(np.inf) if nz else float(-np.log(pt).mean())
    clipped = float(-np.log(np.maximum(pt, EPS_CLIP)).mean())
    return {"strict_nll": strict, "clipped_nll": clipped, "n_true_class_zero": nz,
            "n_exact_zero_entries": int((P == 0).sum())}


def brier(P: np.ndarray, y: np.ndarray) -> dict:
    n, K = P.shape
    E = P.copy()
    E[np.arange(n), y] -= 1.0
    sq = E ** 2
    comp_out = sq.mean(0)                                   # B_c, output-column decomposition
    row = sq.sum(1)
    comp_true = np.array([row[y == c].mean() if (y == c).any() else np.nan for c in range(K)])
    return {"brier": float(row.mean()), "brier_output_component": comp_out, "brier_given_true": comp_true}


def confusion(y: np.ndarray, yhat: np.ndarray, K: int) -> np.ndarray:
    return np.bincount(y * K + yhat, minlength=K * K).reshape(K, K)


def prf(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted > 0, tp / predicted, np.nan)
        recall = np.where(support > 0, tp / support, np.nan)
        p0 = np.nan_to_num(precision)
        r0 = np.nan_to_num(recall)
        f1 = np.where(p0 + r0 > 0, 2 * p0 * r0 / (p0 + r0), 0.0)
    n = cm.sum()
    return {"precision": precision, "recall": recall, "f1": f1, "support": support, "predicted": predicted,
            "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * support).sum() / support.sum()),
            "balanced_accuracy": float(np.nanmean(recall)),
            "macro_precision_defined": float(np.nanmean(precision))}


def average_precision(score: np.ndarray, positive: np.ndarray) -> float:
    """Step-function AP over distinct thresholds (ties share one threshold), as in scikit-learn."""
    npos = int(positive.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, t = score[order], positive[order].astype(np.int64)
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]     # last index of each tie group
    tps = np.cumsum(t)[distinct]
    fps = (distinct + 1) - tps
    prec = tps / (tps + fps)
    rec = tps / npos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(((rec - rec_prev) * prec).sum())


def ece_top_label(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    return _ece(conf, correct, n_bins)


def _bin_index(conf: np.ndarray, n_bins: int) -> np.ndarray:
    # right-closed bins (a, b]; the first bin also contains 0
    return np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)


def _ece(conf: np.ndarray, outcome: np.ndarray, n_bins: int) -> float:
    b = _bin_index(conf, n_bins)
    n = len(conf)
    cnt = np.bincount(b, minlength=n_bins)
    sc = np.bincount(b, weights=conf, minlength=n_bins)
    so = np.bincount(b, weights=outcome, minlength=n_bins)
    m = cnt > 0
    return float((np.abs(sc[m] - so[m])).sum() / n)


def classwise_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> np.ndarray:
    K = P.shape[1]
    return np.array([_ece(P[:, c], (y == c).astype(float), n_bins) for c in range(K)])


def per_class_nll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    pt = true_prob(P, y)
    with np.errstate(divide="ignore"):
        nl = -np.log(pt)
    K = P.shape[1]
    return np.array([nl[y == c].mean() if (y == c).any() else np.nan for c in range(K)])


def confidence_profile(P: np.ndarray, y: np.ndarray) -> dict:
    n, K = P.shape
    order = np.argsort(-P, axis=1, kind="stable")
    top1, top2 = order[:, 0], order[:, 1]
    p_sorted = np.take_along_axis(P, order, 1)
    rank = np.argmax(order == y[:, None], axis=1) + 1                 # 1 = most probable
    correct = top1 == y
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(P > 0, P * np.log(P), 0.0)).sum(1)
    conf = p_sorted[:, 0]
    margin = p_sorted[:, 0] - p_sorted[:, 1]
    pt = true_prob(P, y)
    out = {"mean_conf_correct": float(conf[correct].mean()) if correct.any() else np.nan,
           "mean_conf_incorrect": float(conf[~correct].mean()) if (~correct).any() else np.nan,
           "mean_p_true": float(pt.mean()), "median_p_true": float(np.median(pt)),
           "mean_rank_true": float(rank.mean()),
           "top1": float((rank <= 1).mean()), "top2": float((rank <= 2).mean()),
           "top3": float((rank <= 3).mean()), "top5": float((rank <= 5).mean()),
           "mean_margin": float(margin.mean()), "mean_margin_incorrect": float(margin[~correct].mean()),
           "mean_entropy": float(ent.mean()),
           "share_conf_ge_0.8_incorrect": float(((conf >= 0.8) & ~correct).mean()),
           "share_incorrect_with_conf_ge_0.8": float((conf[~correct] >= 0.8).mean()),
           "share_incorrect_true_is_rank2": float((rank[~correct] == 2).mean()),
           "share_incorrect_margin_lt_0.1": float((margin[~correct] < 0.1).mean())}
    return out, {"rank": rank, "margin": margin, "entropy": ent, "conf": conf, "top1": top1, "top2": top2}


__all__ = ["log_loss", "brier", "confusion", "prf", "average_precision", "ece_top_label", "classwise_ece",
           "per_class_nll", "confidence_profile", "true_prob", "EPS_CLIP"]
