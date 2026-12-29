r"""Experiment 11, F3: smoothing / back-off estimators for count-based next-event chains.

Context hierarchy (one chain, most general first). Levels l = 0..L:
  l = 0     the unconditional class distribution;
  l = 1     the current event e_t;
  l = 2     (e_t, q)                         only when a discrete state q is used (S-DISC / T-DISC / product);
  l = ...   (c_j, q) or c_j for suffix lengths j = 2..w, where c_j = (e_{t-j+1},...,e_t).
Without a state, the levels are 0, e_t, c_2, ..., c_w. With a state, the levels are 0, e_t, (e_t, q), (c_2, q), ...,
(c_w, q); the state is attached at the first level above e_t. (The historical SMARKOV used a different, hard back-off
order: (c_w, q) ... (e_t, q), then the history-only chain.)

Estimators. C_l(x, k) are training counts of the level-l context of row x, and N_l(x) = sum_k C_l(x, k).
  * "hd" (interpolated hierarchical Dirichlet; MacKay & Peto 1995):
        p_0(k) = (N_k + beta / K) / (N + beta),
        p_l(k | x) = (C_l(x, k) + beta * p_{l-1}(k | x)) / (N_l(x) + beta).
    An unseen context (N_l = 0) returns p_{l-1}. One concentration beta > 0 is tuned.
  * "ad" (interpolated absolute discounting, Kneser-Ney style without continuation counts):
        p_l(k | x) = max(C_l - d, 0) / N_l + d * T_l(x) / N_l * p_{l-1}(k | x),   T_l = #{k : C_l(x, k) > 0},
    p_l = p_{l-1} if N_l = 0; base level p_0 = (N_k + 1) / (N + K); discount 0 < d < 1 is tuned.
  * "hard" (the existing hard back-off with tuned alpha AND n_min): implemented by the historical classes
    MarkovBackoff / SpatialMarkov; experiment 11 only widens the grid (n_min was fixed at 20).
All estimators give strictly positive probabilities (beta > 0; d < 1 and p_0 > 0), which sum to 1 exactly.
"""
from __future__ import annotations

import numpy as np

K = 15
V = 16


def _codes(ids: np.ndarray) -> np.ndarray:
    code = np.zeros(len(ids), dtype=np.int64)
    for j in range(ids.shape[1]):
        code = code * V + ids[:, j]
    return code


def level_keys(H: np.ndarray, q: np.ndarray | None, n_states: int) -> list[np.ndarray]:
    """Integer context key of every row at every level >= 1 (list index l - 1)."""
    H = np.asarray(H, np.int64)
    w = H.shape[1]
    keys = [H[:, -1].copy()]
    if q is not None:
        keys.append(H[:, -1] * n_states + q)
    for j in range(2, w + 1):
        c = _codes(H[:, w - j:])
        keys.append(c * n_states + q if q is not None else c)
    return keys


class InterpolatedChain:
    def __init__(self, method: str, param: float, n_states: int = 1):
        if method not in ("hd", "ad"):
            raise ValueError(method)
        self.method, self.param, self.n_states = method, float(param), int(n_states)

    def fit(self, H, q, y):
        y = np.asarray(y, np.int64)
        self.n = np.bincount(y, minlength=K).astype(float)       # counts do not depend on the parameter, so one
        self.tables = []                                          # fit serves every grid value (set .param)
        for key in level_keys(H, q, self.n_states):
            uk, inv = np.unique(key, return_inverse=True)
            cnt = np.zeros((len(uk), K))
            np.add.at(cnt, (inv, y), 1)
            self.tables.append((uk, cnt))
        return self

    def predict_proba(self, H, q):
        keys = level_keys(H, q, self.n_states)
        n = self.n
        p0 = (n + self.param / K) / (n.sum() + self.param) if self.method == "hd" else (n + 1.0) / (n.sum() + K)
        p = np.tile(p0, (len(keys[0]), 1))
        for key, (uk, cnt) in zip(keys, self.tables):
            pos = np.searchsorted(uk, key)
            pos_c = np.minimum(pos, len(uk) - 1)
            hit = (pos < len(uk)) & (uk[pos_c] == key)
            C = np.zeros_like(p)
            C[hit] = cnt[pos_c[hit]]
            N = C.sum(1, keepdims=True)
            if self.method == "hd":
                p = (C + self.param * p) / (N + self.param)
            else:
                d = self.param
                T = (C > 0).sum(1, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    new = (np.maximum(C - d, 0.0) + d * T * p) / N
                p = np.where(N > 0, new, p)
        return p / p.sum(1, keepdims=True)


__all__ = ["InterpolatedChain", "level_keys"]
