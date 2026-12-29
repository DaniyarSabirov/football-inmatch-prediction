"""Experiment 11: paired match-level (cluster) bootstrap for pooled row metrics.

The resampling unit is the match (304 development matches). A replicate draws 304 matches with replacement
(multiplicity weights m_g), and every compared method is evaluated on the SAME draw (paired). Pooled metrics are
recomputed from per-match sufficient statistics:
  * log loss / Brier: per-match sums of row losses and row counts -> sum_g m_g S_g / sum_g m_g n_g;
  * accuracy / macro-F1 / balanced accuracy: per-match K x K confusion matrices -> sum_g m_g CM_g.
Intervals are percentile intervals. seed 7 and B = 1000 follow the earlier experiments.
"""
from __future__ import annotations

import numpy as np

K = 15


def draws(n_groups: int, B: int = 1000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(B, n_groups))
    return np.stack([np.bincount(r, minlength=n_groups) for r in idx]).astype(np.float64)   # (B, G)


def group_index(match: np.ndarray) -> tuple[np.ndarray, int]:
    _, g = np.unique(match, return_inverse=True)
    return g, int(g.max()) + 1


def per_group_sum(values: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    return np.bincount(g, weights=values, minlength=G)


def per_group_confusion(y: np.ndarray, yhat: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    return np.bincount((g * K + y) * K + yhat, minlength=G * K * K).reshape(G, K, K).astype(np.float64)


def macro_f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """cm: (..., K, K) -> macro-F1 over all K classes (absent / never-predicted classes count as 0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup = cm.sum(-1)
    pred = cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(sup + pred > 0, 2 * tp / (sup + pred), 0.0)
    return f1.mean(-1)


def balanced_accuracy_from_cm(cm: np.ndarray) -> np.ndarray:
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup = cm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sup > 0, tp / sup, np.nan)
    return np.nanmean(r, axis=-1)


def pooled_mean_reps(sums: np.ndarray, counts: np.ndarray, W: np.ndarray) -> np.ndarray:
    return (W @ sums) / (W @ counts)


def ci(r: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    r = np.asarray(r, float)
    if not np.isfinite(r).all():
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(r, a)), float(np.quantile(r, 1 - a))


__all__ = ["draws", "group_index", "per_group_sum", "per_group_confusion", "macro_f1_from_cm",
           "balanced_accuracy_from_cm", "pooled_mean_reps", "ci"]
