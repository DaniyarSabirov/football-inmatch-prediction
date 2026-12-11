r"""Count-based / generative model families of experiment 9 (numpy only; no torch, no xgboost).

Notation: x_t^{(w)} = (e_{t-w+1}, ..., e_t) history ids (<START> = 15), s_t the experiment-8 spatial vector,
q(s_t) a registered DISCRETE spatial state (S-DISC-*), K = 15 classes, a > 0 Lidstone pseudo-count.

1. Hybrid naive Bayes (HNB). Class-conditional independence of every input given the next event:

       log P(k | x, s) = log pi_k + sum_j log P(e_j | k) + sum_f log p(s_f | k) - log Z,

   pi_k = N_k / N (counted ONCE), log Z by log-sum-exp. History positions: categorical Lidstone
   (identical to the unified benchmark's CategoricalNB, hence to sklearn CategoricalNB). Spatial feature f,
   by its registered type:
   - categorical zone ids, binary indicators: categorical over the registered levels + a missing level;
   - counts: categorical over {0, ..., cap-1, >= cap} + a missing level (no distributional assumption);
   - continuous (metres, radians, m^2, fractions):
       * ``hist``  : histogram density with B equal-frequency bins whose cut points come from the FIT
                     partition only (+ a missing level). The class-conditional density is
                     P(bin | k) / width(bin); the widths are common to all classes and cancel in the posterior,
                     so the categorical bin likelihood is exact for the histogram estimator;
       * ``gauss`` : N(s_f; mu_{f,k}, sigma^2_{f,k}) on the observed values, sigma^2 floored at
                     1e-3 x the pooled variance; missingness enters as a Bernoulli factor P(missing_f | k).
   Missing values are their own level (hist / categorical) or a Bernoulli factor (gauss): missingness is
   informative here (it encodes an unresolved snapshot orientation or an empty player set), so it is
   modelled, not marginalised.

2. Spatially conditioned Markov chain (SMARKOV). For context length j = w, ..., 1 the suffix
   c_j = (e_{t-j+1}, ..., e_t) is combined with q = q(s_t); the longest (c_j, q) with at least m training
   rows is used with additive smoothing p(k | c_j, q) = (C(c_j, q, k) + a) / (C(c_j, q) + K a); if none
   qualifies the ORIGINAL history-only back-off chain (unified MarkovBackoff, same a and m) is used, which
   itself falls back to p(k | e_t) and the frequency table. With a constant q the model reduces exactly to
   MarkovBackoff (tested). With w = 0 the model is the conditional frequency p(k | q) (fallback: frequency).

3. Windowed HMM (exploratory, adapted). A categorical HMM (historical ``categorical_hmm.CategoricalHMM``,
   unchanged) is trained by Baum-Welch on the outer-training sequences. Prediction for row t uses ONLY the
   window x_t^{(w)} (and q(s_t) at time t for the zone variant): forward filtering starts at the window's
   first observation from the stationary state distribution (or from the start distribution when the
   window reaches the sequence start), alpha_t = p(z_t | window), and
       p(e_{t+1} = v | window) = sum_j (sum_i alpha_t(i) A_ij) M_jv.
   Lag zones are not used (they would be previous snapshots); the zone at t enters through B^Z.
"""

from __future__ import annotations

import numpy as np

from src.sequence_models.event_history import N_CATEGORIES, PAD, aggregate_cells
from src.spatial_experiment8.models import CATEGORICAL_LEVELS
from src.spatial_experiment8.registry import FEATURES as SPATIAL_FEATURES
from src.unified_benchmark.fast_models import CategoricalNB, MarkovBackoff, _codes

K = 15
_UNITS = {f["name"]: f["units"] for f in SPATIAL_FEATURES}
_KIND = {f["name"]: f["kind"] for f in SPATIAL_FEATURES}


def feature_type(name: str) -> str:
    """Registered type of a spatial column: categorical | binary | count | continuous."""
    base = name.replace("_excl_gk", "")
    if _KIND.get(base) == "categorical":
        return "categorical"
    u = _UNITS[base]
    if u == "binary":
        return "binary"
    if u == "count":
        return "count"
    return "continuous"


def logsumexp_normalise(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# ============================================================================ hybrid naive Bayes
class SpatialDiscretiser:
    """Maps each spatial column to integer levels; cut points fitted on the fit partition only."""

    def __init__(self, columns: list[str], n_bins: int = 10, count_cap: int = 6, continuous: str = "hist"):
        self.columns, self.n_bins, self.count_cap, self.continuous = list(columns), int(n_bins), int(count_cap), continuous
        self.types = [feature_type(c) for c in self.columns]
        self.edges: dict[int, np.ndarray] = {}
        self.n_levels: list[int] = []

    def fit(self, S: np.ndarray) -> "SpatialDiscretiser":
        self.n_levels = []
        for j, (c, t) in enumerate(zip(self.columns, self.types)):
            v = S[:, j]
            if t == "categorical":
                self.n_levels.append(CATEGORICAL_LEVELS[c.replace("_excl_gk", "")] + 1)
            elif t == "binary":
                self.n_levels.append(3)
            elif t == "count":
                self.n_levels.append(self.count_cap + 2)
            else:
                obs = v[~np.isnan(v)]
                qs = np.quantile(obs, np.linspace(0, 1, self.n_bins + 1)[1:-1]) if len(obs) else np.array([])
                e = np.unique(qs)
                self.edges[j] = e
                self.n_levels.append(len(e) + 2)       # len(e) + 1 bins + missing
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        out = np.zeros(S.shape, dtype=np.int64)
        for j, (c, t) in enumerate(zip(self.columns, self.types)):
            v = S[:, j]
            miss = np.isnan(v)
            L = self.n_levels[j]
            if t == "categorical":
                lv = np.where(miss, 0, v).astype(np.int64)
                if ((lv < 0) | (lv >= L - 1)).any():
                    raise ValueError(f"{c}: level outside the registered levels")
            elif t == "binary":
                lv = np.where(miss, 0, v).astype(np.int64)
                if ((lv < 0) | (lv > 1)).any():
                    raise ValueError(f"{c}: binary value outside {{0, 1}}")
            elif t == "count":
                lv = np.minimum(np.where(miss, 0, v), self.count_cap).astype(np.int64)
                if (lv < 0).any():
                    raise ValueError(f"{c}: negative count")
            else:
                lv = np.searchsorted(self.edges[j], np.where(miss, 0.0, v), side="right")
            out[:, j] = np.where(miss, L - 1, lv)
        return out


class HybridNB:
    def __init__(self, alpha: float, columns: list[str], continuous: str = "hist", n_bins: int = 10, count_cap: int = 6,
                 var_floor: float = 1e-3):
        self.alpha, self.columns, self.continuous = float(alpha), list(columns), continuous
        self.disc = SpatialDiscretiser(columns, n_bins, count_cap, continuous)
        self.var_floor = float(var_floor)

    def fit(self, H: np.ndarray, S: np.ndarray, y: np.ndarray) -> "HybridNB":
        y = np.asarray(y, dtype=np.int64)
        a = self.alpha
        nk = np.bincount(y, minlength=K).astype(float)
        if (nk == 0).any():
            raise ValueError("a class is absent from the training labels")
        self.log_prior = np.log(nk / nk.sum())                  # the ONLY prior term
        self.hist = CategoricalNB(a).fit(H, y) if H.shape[1] else None
        self.log_theta_s = []
        self.gauss = {}
        if self.columns:
            self.disc.fit(S)
            Z = self.disc.transform(S)
            for j, L in enumerate(self.disc.n_levels):
                if self.continuous == "gauss" and self.disc.types[j] == "continuous":
                    v = S[:, j]
                    obs = ~np.isnan(v)
                    pooled = np.nanvar(v) if obs.any() else 1.0
                    mu, var = np.zeros(K), np.zeros(K)
                    for k in range(K):
                        vk = v[(y == k) & obs]
                        mu[k] = vk.mean() if len(vk) else np.nanmean(v)
                        var[k] = vk.var() if len(vk) > 1 else pooled
                    var = np.maximum(var, self.var_floor * max(pooled, 1e-12))
                    miss_k = np.array([((y == k) & ~obs).sum() for k in range(K)], float)
                    p_miss = (miss_k + a) / (nk + 2 * a)
                    self.gauss[j] = (mu, var, np.log(p_miss), np.log1p(-p_miss))
                    self.log_theta_s.append(None)
                else:
                    c = np.zeros((L, K))
                    np.add.at(c, (Z[:, j], y), 1)
                    self.log_theta_s.append(np.log((c + a) / (nk + a * L)))
        return self

    def joint_log(self, H: np.ndarray, S: np.ndarray) -> np.ndarray:
        n = len(H)
        if self.hist is not None:
            # history log-likelihood sum_j log theta_j (CategoricalNB stores its own prior; remove it so pi is counted once)
            cells, _, _, inv = aggregate_cells(np.asarray(H, dtype=np.int64))
            zc = np.zeros((len(cells), K))
            for j in range(self.hist.w):
                zc += self.hist.log_theta[j][cells[:, j]]
            z = zc[inv] + self.log_prior
        else:
            z = np.tile(self.log_prior, (n, 1))
        if self.columns:
            Z = self.disc.transform(S)
            for j in range(len(self.columns)):
                if j in self.gauss:
                    mu, var, lpm, lpo = self.gauss[j]
                    v = S[:, j]
                    obs = ~np.isnan(v)
                    ll = np.empty((n, K))
                    ll[~obs] = lpm
                    vo = v[obs][:, None]
                    ll[obs] = lpo - 0.5 * (np.log(2 * np.pi * var) + (vo - mu) ** 2 / var)
                    z += ll
                else:
                    z += self.log_theta_s[j][Z[:, j]]
        return z

    def predict_proba(self, H: np.ndarray, S: np.ndarray) -> np.ndarray:
        return logsumexp_normalise(self.joint_log(H, S))


# ============================================================================ discrete spatial states
def discrete_state(name: str, feats) -> np.ndarray:
    """q(s_t) of a registered S-DISC representation; integer levels (fixed, registered cut points)."""
    if name == "S-DISC-ZONE":
        z = feats["actor_pitch_zone"].to_numpy(np.float64)
        if np.isnan(z).any() or ((z < 0) | (z > 8)).any():
            raise ValueError("actor_pitch_zone outside 0..8")
        return z.astype(np.int64)
    if name == "S-DISC-PRESS":
        v = feats["opponents_within_5m"].to_numpy(np.float64)
        q = np.where(np.isnan(v), 3, np.minimum(np.nan_to_num(v, nan=0.0), 2)).astype(np.int64)
        return q
    if name == "S-DISC-ZP":
        return discrete_state("S-DISC-ZONE", feats) * 4 + discrete_state("S-DISC-PRESS", feats)
    raise KeyError(name)


DISCRETE_LEVELS = {"S-DISC-ZONE": 9, "S-DISC-PRESS": 4, "S-DISC-ZP": 36}


# ============================================================================ spatial Markov chain
class SpatialMarkov:
    def __init__(self, alpha: float, min_count: int = 20, n_states: int = 1):
        self.alpha, self.min_count, self.n_states = float(alpha), int(min_count), int(n_states)

    def fit(self, H: np.ndarray, q: np.ndarray, y: np.ndarray) -> "SpatialMarkov":
        H = np.asarray(H, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)
        q = np.asarray(q, dtype=np.int64)
        self.w = H.shape[1]
        a = self.alpha
        n = np.bincount(y, minlength=K).astype(float)
        self.freq = (n + a) / (n.sum() + K * a)
        self.base = MarkovBackoff(a, self.min_count, True).fit(H, y) if self.w else None
        self.levels = {}
        for j in range(self.w, -1, -1):           # j = 0: q alone (used only when w = 0)
            if j == 0 and self.w > 0:
                continue
            code = (_codes(H[:, self.w - j:]) if j else np.zeros(len(y), np.int64)) * self.n_states + q
            uc, inv = np.unique(code, return_inverse=True)
            cnt = np.zeros((len(uc), K))
            np.add.at(cnt, (inv, y), 1)
            tot = cnt.sum(axis=1)
            keep = tot >= self.min_count
            self.levels[j] = (uc[keep], (cnt[keep] + a) / (tot[keep, None] + K * a))
        return self

    def predict_proba(self, H: np.ndarray, q: np.ndarray) -> np.ndarray:
        H = np.asarray(H, dtype=np.int64)
        q = np.asarray(q, dtype=np.int64)
        p = self.base.predict_proba(H) if self.w else np.tile(self.freq, (len(q), 1))
        self.level_used = np.zeros(len(q), dtype=np.int64)      # 0 = history-only fallback (or frequency)
        done = np.zeros(len(q), bool)
        for j in sorted(self.levels, reverse=True):
            uc, tab = self.levels[j]
            if not len(uc):
                continue
            code = (_codes(H[:, self.w - j:]) if j else np.zeros(len(q), np.int64)) * self.n_states + q
            pos = np.searchsorted(uc, code)
            hit = (pos < len(uc)) & (uc[np.minimum(pos, len(uc) - 1)] == code) & ~done
            p[hit] = tab[pos[hit]]
            self.level_used[hit] = j + 100           # 100 + j: spatial level with history suffix j
            done |= hit
        return p


# ============================================================================ windowed HMM prediction
def stationary(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(A.T)
    i = int(np.argmin(np.abs(vals - 1.0)))
    v = np.abs(np.real(vecs[:, i]))
    return v / v.sum()


def hmm_window_predict(model, H: np.ndarray, seq_pos: np.ndarray, zone_t: np.ndarray | None = None) -> np.ndarray:
    """p(e_{t+1} | window) for every row (see module docstring).

    H: (n, w) ids with PAD = 15 before the sequence start; seq_pos: position t of e_t in its (match, period)
    sequence (0-based). The window's first observed event is the sequence's first event iff its position
    t - (w - 1) + (#PAD) equals 0; then filtering starts from the start distribution, otherwise from the
    stationary distribution of A (the state marginal of a long-running chain)."""
    H = np.asarray(H, dtype=np.int64)
    seq_pos = np.asarray(seq_pos, dtype=np.int64)
    n, w = H.shape
    A, start = model.transmat, model.startprob
    pi_st = stationary(A)
    BE = model.event_emission if model.emission != "joint" else model.joint_emission.sum(axis=2)
    n_pad = (H == PAD).sum(axis=1)
    first_pos = seq_pos - (w - 1) + n_pad                      # sequence position of the first observed event
    if (first_pos < 0).any():
        raise ValueError("window inconsistent with seq_pos")
    init = np.where((first_pos == 0)[:, None], start[None, :], pi_st[None, :])
    alpha = np.zeros((n, A.shape[0]))
    started = np.zeros(n, bool)
    for j in range(w):
        e = H[:, j]
        obs = e != PAD
        if (~obs & started).any():
            raise ValueError("<START> after an observed event")
        pred = np.where(started[:, None], alpha @ A, init)
        b = BE[:, np.where(obs, e, 0)].T                         # (n, S): P(e_j | state)
        if j == w - 1 and zone_t is not None and model.emission == "factorized":
            zt = np.asarray(zone_t, dtype=np.int64)
            bz = model.zone_emission[:, np.maximum(zt, 0)].T
            b = b * np.where((zt >= 0)[:, None], bz, 1.0)
        new = pred * b
        new /= new.sum(axis=1, keepdims=True)
        alpha = np.where(obs[:, None], new, alpha)
        started |= obs
    p = (alpha @ A) @ BE
    return p / p.sum(axis=1, keepdims=True)


__all__ = ["HybridNB", "SpatialDiscretiser", "SpatialMarkov", "discrete_state", "DISCRETE_LEVELS",
           "hmm_window_predict", "stationary", "feature_type", "logsumexp_normalise"]
