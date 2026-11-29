r"""Experiment 7: Random Forest with a five-event history (RF-H5).

Task ``actions15_360current_v1`` (``docs/canonical_prediction_protocol.md``), unchanged.

Input. The XGB-H5 / MLR-H5 / MLP-H5 / LSTM-H5 history :math:`X_t = (E_{t-4}, \dots, E_t)` from
``event_history.HistoryRows`` (not re-implemented), encoded by ``event_history.encode`` (the
XGB-H5 encoder, unchanged) as the position-specific one-hot vector
:math:`\mathbf{x}_t = \phi(X_t) \in \{0, 1\}^{79}` (blocks :math:`E_{t-4}, \dots, E_{t-1}`: 16
categories incl. ``<START>``; :math:`E_t`: 15). Every row has exactly one active column per block.
Class ids are never used as ordinal numbers.

Model (scikit-learn ``RandomForestClassifier``, Breiman 2001). :math:`B` classification trees
:math:`T_1, \dots, T_B` are grown independently (bagging, not boosting): tree :math:`b` is fitted to
a bootstrap sample of the training rows, represented in scikit-learn by integer multiplicities
:math:`w_{b,i}` passed as sample weights, and every split is chosen by weighted Gini impurity
among a random subset of :math:`m_{try}` features drawn afresh at that node. With :math:`L_b(\mathbf{x})`
the leaf reached by :math:`\mathbf{x}` in tree :math:`b` and :math:`p_{b,c}(\mathbf{x})` the
weighted class fraction of that leaf,

.. math::
   \hat p_c(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} p_{b,c}(\mathbf{x}),

i.e. probability averaging (``predict_proba``), not hard voting and not a softmax. Leaf
fractions can be exactly 0, so :math:`\hat p_c(\mathbf{x}) = 0` is possible.

Log loss. The canonical evaluator is UNCLIPPED (``evaluation_v2.log_loss_sum``): a zero
probability on the observed class contributes :math:`+\infty`. Researcher decision of
2026-11-26: hyperparameter selection and the headline use exactly this convention; a
prespecified, descriptive-only sensitivity analysis additionally reports the scikit-learn 1.9
convention :math:`-\log \mathrm{clip}(\hat p_{y}, \varepsilon, 1 - \varepsilon)`,
:math:`\varepsilon` = float64 machine epsilon, for all models (never used for any choice).

Nested CV (protocol of experiments 5 / 6A / 6B / 6C): for each outer fold, leave-one-inner-fold-
out over the other 4 folds. Each candidate is fitted on 3 inner folds and scored on the held
inner fold; the candidate with the smallest pooled inner-validation log loss (ties: lower
candidate index; :math:`+\infty` allowed) is refitted on ALL outer-training rows with the
primary seed and two prespecified robustness seeds, and predicts the outer-validation rows.
No early stopping, no out-of-bag scoring, no warm start.

Reproducibility. ``random_state`` of every forest is derived with ``numpy.random.SeedSequence``
of (base seed, outer fold, inner fold + 1 (0 = refit), candidate index, replicate), the
convention of experiment 6B. Trees are built with ``n_jobs`` threads (each tree's random state
is drawn before the parallel section, so the fitted trees do not depend on ``n_jobs``);
probabilities are always computed with ``n_jobs = 1`` because scikit-learn accumulates the per-tree
probabilities under a lock in thread-completion order, which would make the float64 sum order
non-deterministic.

Checkpoints. Every completed fit is committed atomically as one ``.npz`` file (read with
``allow_pickle=False``; no pickle is ever loaded) holding its identifiers, its held-out
predictions and, for outer refits, the complete fitted forest as plain arrays
(``ForestArrays``). A restarted run loads completed fits after verifying their identifiers and
recomputes only missing fits; an interrupted fit is simply restarted.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .canonical_task import CLASSES, K
from .evaluation_v2 import bootstrap_multiplicities
from .event_history import N_CATEGORIES, PAD, HistoryError, aggregate_cells, encode, position_label
from .splits import FoldAssignment, LeakageError
from .xgboost_h2_experiment import CheckpointMismatch, atomic_write_bytes, sha256_bytes

FEATURE_SET = "RF-H5"
N_PREVIOUS = 4
WIDTHS = [N_CATEGORIES] * N_PREVIOUS + [K]                      # [16, 16, 16, 16, 15]
OFFSETS = np.r_[0, np.cumsum(WIDTHS)[:-1]].astype(np.int64)     # [0, 16, 32, 48, 64]
N_INPUT = int(sum(WIDTHS))                                      # 79
CLIP_EPS = float(np.finfo(np.float64).eps)                      # sklearn 1.9 log_loss convention (sensitivity only)
CANDIDATE_KEYS = {"name", "n_estimators", "max_depth", "min_samples_leaf", "max_features"}
REQUIRED_SHARED = {"criterion": "gini", "bootstrap": True, "max_samples": None, "class_weight": None, "oob_score": False,
                   "warm_start": False, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "max_leaf_nodes": None,
                   "min_impurity_decrease": 0.0, "ccp_alpha": 0.0}


class InvalidConfiguration(ValueError):
    """A candidate or shared setting outside the frozen experiment-7 design."""


class Interrupted(RuntimeError):
    """Raised by the test hook ``stop_after_new_fits`` to simulate a killed process."""


# ============================================================================ input
def design_matrix(ids: np.ndarray) -> np.ndarray:
    """(n, 79) float32 one-hot design of history ids (columns E_{t-4}..E_t) via
    ``event_history.encode`` (the XGB-H5 encoder); verifies one active column per block."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 2 or ids.shape[1] != N_PREVIOUS + 1:
        raise HistoryError("expected (n, 5) history ids E_{t-4}..E_t")
    x, names = encode(ids)
    if x.shape[1] != N_INPUT or len(names) != N_INPUT:
        raise HistoryError("one-hot design does not have 79 columns")
    for j, (off, w) in enumerate(zip(OFFSETS, WIDTHS)):
        if not np.array_equal(x[:, off:off + w].sum(axis=1), np.ones(len(x), dtype=np.float32)):
            raise HistoryError(f"block {position_label(N_PREVIOUS - j)} does not have exactly one active column")
    return np.ascontiguousarray(x, dtype=np.float32)


def column_position(col: int) -> str:
    """History-position label of design column ``col``."""
    j = int(np.searchsorted(OFFSETS, col, side="right") - 1)
    return position_label(N_PREVIOUS - j)


# ============================================================================ configuration
def derive_seed(*parts: int) -> int:
    """Seed convention of experiment 6B: SeedSequence(parts) -> one uint32."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, dtype=np.uint32)[0])


def validate_candidate(c: dict) -> None:
    if set(c) != CANDIDATE_KEYS:
        raise InvalidConfiguration(f"candidate keys {sorted(c)} != {sorted(CANDIDATE_KEYS)}")
    if not (isinstance(c["n_estimators"], int) and c["n_estimators"] >= 1):
        raise InvalidConfiguration("n_estimators must be a positive integer")
    if c["max_depth"] is not None and not (isinstance(c["max_depth"], int) and c["max_depth"] >= 1):
        raise InvalidConfiguration("max_depth must be None or a positive integer")
    if not (isinstance(c["min_samples_leaf"], int) and c["min_samples_leaf"] >= 1):
        raise InvalidConfiguration("min_samples_leaf must be a positive integer (row count, not a fraction)")
    mf = c["max_features"]
    if not (mf == "sqrt" or (isinstance(mf, float) and 0.0 < mf <= 1.0)):
        raise InvalidConfiguration("max_features must be 'sqrt' or a float in (0, 1]")


def validate_shared(shared: dict) -> None:
    if shared != REQUIRED_SHARED:
        diff = {k: (shared.get(k), v) for k, v in REQUIRED_SHARED.items() if shared.get(k) != v}
        extra = sorted(set(shared) - set(REQUIRED_SHARED))
        raise InvalidConfiguration(f"shared settings differ from the frozen design: {diff}; unexpected keys {extra}")


def m_try(max_features, n_features: int = N_INPUT) -> int:
    """Nominal number of candidate features per split (scikit-learn 1.9 rule)."""
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    return max(1, int(max_features * n_features))


def make_forest(candidate: dict, shared: dict, seed: int, n_jobs: int) -> RandomForestClassifier:
    validate_candidate(candidate)
    validate_shared(shared)
    params = {k: v for k, v in candidate.items() if k != "name"}
    return RandomForestClassifier(**params, **shared, random_state=int(seed), n_jobs=int(n_jobs), verbose=0)


# ============================================================================ probabilities
def canonical_proba(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """(n, 15) float64 probabilities in canonical class order from ``model.predict_proba``.

    ``classes_`` must be a sorted subset of 0..14 (labels are canonical ids, no label encoder);
    a class absent from the TRAINING set (never the case for canonical folds, but handled)
    gets probability 0. Computed with ``n_jobs = 1``: fixed tree order of the float64 sum."""
    classes = np.asarray(model.classes_)
    if classes.dtype.kind not in "iu" or not np.array_equal(classes, np.unique(classes)) or classes.min() < 0 or classes.max() >= K:
        raise ValueError(f"classes_ {classes} are not canonical ids")
    jobs = model.n_jobs
    try:
        model.n_jobs = 1
        p = model.predict_proba(X)
    finally:
        model.n_jobs = jobs
    out = np.zeros((X.shape[0], K), dtype=np.float64)          # shape[0]: also valid for sparse input
    out[:, classes] = p
    return out


def check_proba(p: np.ndarray, tol: float) -> None:
    """Finite, non-negative (zeros allowed), 15 columns, rows sum to 1 within ``tol``."""
    if p.ndim != 2 or p.shape[1] != K:
        raise ValueError(f"probability matrix has shape {p.shape}, expected (n, {K})")
    if not np.isfinite(p).all() or (p < 0).any() or np.abs(p.sum(axis=1) - 1).max() > tol:
        raise ValueError("invalid probabilities")


def nll_rows(p_true: np.ndarray) -> np.ndarray:
    """Canonical (unclipped) per-row loss -log p; +inf where p == 0."""
    with np.errstate(divide="ignore"):
        return -np.log(np.asarray(p_true, dtype=np.float64))


def clipped_nll_rows(p_true: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    """SENSITIVITY convention only (sklearn 1.9 ``log_loss``): -log clip(p, eps, 1 - eps)."""
    return -np.log(np.clip(np.asarray(p_true, dtype=np.float64), eps, 1 - eps))


# ============================================================================ forest as plain arrays
ARRAY_FIELDS = ("tree_offsets", "left", "right", "feature", "threshold", "value", "n_node_samples",
                "weighted_n_node_samples", "impurity", "tree_random_state", "tree_max_depth", "classes")


@dataclass
class ForestArrays:
    """A fitted forest as concatenated tree arrays (no pickle). Node ids are global; tree b
    owns nodes ``tree_offsets[b]:tree_offsets[b+1]``; children (-1 = leaf) are global ids.
    ``value`` holds scikit-learn's stored weighted class fractions, aligned to canonical
    columns (0 for a class absent from training)."""

    tree_offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    value: np.ndarray
    n_node_samples: np.ndarray
    weighted_n_node_samples: np.ndarray
    impurity: np.ndarray
    tree_random_state: np.ndarray
    tree_max_depth: np.ndarray
    classes: np.ndarray

    @classmethod
    def from_model(cls, model: RandomForestClassifier) -> "ForestArrays":
        parts = {k: [] for k in ("left", "right", "feature", "threshold", "value", "n", "w", "imp")}
        offsets, off = [0], 0
        classes = np.asarray(model.classes_, dtype=np.int64)
        for est in model.estimators_:
            t = est.tree_
            n = t.node_count
            if t.value.shape[1] != 1 or t.value.shape[2] != len(classes):
                raise ValueError("unexpected tree value shape")
            lf, rt = t.children_left.astype(np.int64), t.children_right.astype(np.int64)
            parts["left"].append(np.where(lf >= 0, lf + off, -1))
            parts["right"].append(np.where(rt >= 0, rt + off, -1))
            parts["feature"].append(t.feature.astype(np.int64))
            parts["threshold"].append(t.threshold.astype(np.float64))
            v = np.zeros((n, K))
            v[:, classes] = t.value[:, 0, :]
            parts["value"].append(v)
            parts["n"].append(t.n_node_samples.astype(np.int64))
            parts["w"].append(t.weighted_n_node_samples.astype(np.float64))
            parts["imp"].append(t.impurity.astype(np.float64))
            off += n
            offsets.append(off)
        return cls(np.asarray(offsets, dtype=np.int64), *(np.concatenate(parts[k]) for k in ("left", "right", "feature", "threshold")),
                   np.concatenate(parts["value"]), np.concatenate(parts["n"]), np.concatenate(parts["w"]), np.concatenate(parts["imp"]),
                   np.asarray([e.random_state for e in model.estimators_], dtype=np.int64),
                   np.asarray([e.tree_.max_depth for e in model.estimators_], dtype=np.int64), classes)

    @property
    def n_trees(self) -> int:
        return len(self.tree_offsets) - 1

    def arrays(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {prefix + k: getattr(self, k) for k in ARRAY_FIELDS}

    @classmethod
    def from_arrays(cls, d, prefix: str = "") -> "ForestArrays":
        return cls(*(np.asarray(d[prefix + k]) for k in ARRAY_FIELDS))

    def sha256(self) -> str:
        h = hashlib.sha256()
        for k in ARRAY_FIELDS:
            a = np.ascontiguousarray(getattr(self, k))
            h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        return h.hexdigest()

    def leaves(self, X: np.ndarray) -> np.ndarray:
        """(n, B) global leaf ids reached by the rows of X (left iff x_j <= threshold, float32 X)."""
        X = np.asarray(X, dtype=np.float32)
        out = np.empty((len(X), self.n_trees), dtype=np.int64)
        rows = np.arange(len(X))
        for b in range(self.n_trees):
            node = np.full(len(X), self.tree_offsets[b], dtype=np.int64)
            active = self.left[node] >= 0
            while active.any():
                nd = node[active]
                go_left = X[rows[active], self.feature[nd]] <= self.threshold[nd]
                node[active] = np.where(go_left, self.left[nd], self.right[nd])
                active = self.left[node] >= 0
            out[:, b] = node
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Same arithmetic as scikit-learn 1.9: ``DecisionTreeClassifier.predict_proba`` returns
        the stored leaf fractions ``tree_.value[leaf]`` unchanged (1.9 stores fractions and does
        not renormalise; older versions stored counts), the forest adds them in tree order into a
        float64 zero matrix and divides by B."""
        leaf = self.leaves(X)
        acc = np.zeros((len(X), K))
        for b in range(self.n_trees):
            acc += self.value[leaf[:, b]]
        acc /= self.n_trees
        return acc

    def predict_proba_ids(self, ids: np.ndarray) -> np.ndarray:
        """Probabilities for history ids, evaluated once per unique history (exact: the forest
        is a deterministic function of x)."""
        cells, _, _, inverse = aggregate_cells(np.asarray(ids))
        return self.predict_proba(design_matrix(cells))[inverse]

    def complexity(self) -> dict:
        n_nodes = np.diff(self.tree_offsets)
        is_leaf = self.left < 0
        leaves = np.add.reduceat(is_leaf.astype(np.int64), self.tree_offsets[:-1])
        leaf_n, leaf_w = self.n_node_samples[is_leaf], self.weighted_n_node_samples[is_leaf]
        q = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        return {"n_trees": self.n_trees, "depth_mean": float(self.tree_max_depth.mean()),
                "depth_median": float(np.median(self.tree_max_depth)), "depth_min": int(self.tree_max_depth.min()),
                "depth_max": int(self.tree_max_depth.max()), "nodes_mean": float(n_nodes.mean()), "nodes_total": int(n_nodes.sum()),
                "leaves_mean": float(leaves.mean()), "leaves_total": int(leaves.sum()),
                **{f"leaf_distinct_rows_q{int(100 * a)}": float(np.quantile(leaf_n, a)) for a in q},
                **{f"leaf_weight_q{int(100 * a)}": float(np.quantile(leaf_w, a)) for a in q},
                "leaf_zero_class_share": float((self.value[is_leaf] == 0).mean())}


def impurity_importance(fa: ForestArrays) -> np.ndarray:
    r"""Own recomputation of scikit-learn's ``feature_importances_`` (mean decrease in impurity):
    per tree :math:`\sum_A W_A G(A) - W_L G(A_L) - W_R G(A_R)` by split feature, normalised to 1
    within the tree; averaged over trees with at least one split; normalised again."""
    per_tree = []
    for b in range(fa.n_trees):
        s, e = fa.tree_offsets[b], fa.tree_offsets[b + 1]
        nodes = np.arange(s, e)
        internal = nodes[fa.left[nodes] >= 0]
        if len(internal) == 0:
            continue
        lf, rt = fa.left[internal], fa.right[internal]
        w, g = fa.weighted_n_node_samples, fa.impurity
        dec = w[internal] * g[internal] - w[lf] * g[lf] - w[rt] * g[rt]
        imp = np.bincount(fa.feature[internal], weights=dec, minlength=N_INPUT) / w[s]
        if imp.sum() > 0:
            imp = imp / imp.sum()
        per_tree.append(imp)
    if not per_tree:
        return np.zeros(N_INPUT)
    m = np.mean(per_tree, axis=0)
    return m / m.sum() if m.sum() > 0 else m


def grouped_importance(importance: np.ndarray) -> dict[str, float]:
    """Sum of column importances per history position."""
    return {position_label(N_PREVIOUS - j): float(importance[off:off + w].sum()) for j, (off, w) in enumerate(zip(OFFSETS, WIDTHS))}


# ============================================================================ checkpoint I/O (no pickle)
def save_npz_atomic(path: Path, meta: dict, arrays: dict[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, __meta__=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    data = buf.getvalue()
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def load_npz_checked(path: Path, identifiers: dict, what: str) -> tuple[dict, dict]:
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads(str(arrays.pop("__meta__")))
    except Exception as exc:  # corrupted, truncated or foreign file
        raise CheckpointMismatch(f"{what}: unreadable checkpoint {path.name} ({exc.__class__.__name__})") from exc
    got = meta.get("identifiers", {})
    if got != identifiers:
        diff = sorted(k for k in set(identifiers) | set(got) if identifiers.get(k) != got.get(k))
        raise CheckpointMismatch(f"{what}: checkpoint identifiers differ ({diff}); refusing to mix runs")
    return meta, arrays


def maxrss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # bytes on macOS


# ============================================================================ nested CV
@dataclass
class NestedResult:
    proba: np.ndarray                                   # primary (replicate 0), raw forest probabilities
    proba_replicates: dict[int, np.ndarray]            # robustness refits (replicates 1..R)
    fold_of_row: np.ndarray
    forest_paths: dict[tuple[int, int], Path] = field(default_factory=dict)   # (fold, replicate) -> completed-fit npz
    importances: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)  # sklearn feature_importances_
    selected: dict[int, dict] = field(default_factory=dict)
    selected_index: dict[int, int] = field(default_factory=dict)
    choices: list[dict] = field(default_factory=list)
    inner_scores: list[dict] = field(default_factory=list)
    fits: list[dict] = field(default_factory=list)
    timings: list[dict] = field(default_factory=list)
    fold_metrics: list[dict] = field(default_factory=list)
    resumed_fits: int = 0
    computed_fits: int = 0


def _rows_sha(rows: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(rows, dtype=np.int64).tobytes())


def run_nested_cv(X: np.ndarray, match_id: np.ndarray, y: np.ndarray, folds: list[FoldAssignment], cfg: dict,
                  ckpt_dir: Path | None = None, identifiers: dict | None = None, trace: list | None = None, log=None,
                  stop_after_new_fits: int | None = None) -> NestedResult:
    """Nested match-grouped CV of the frozen candidates; see the module docstring.

    ``X``: (n, 79) float32 design of ALL eligible rows; rows are selected by match id only.
    ``stop_after_new_fits`` (tests): raise ``Interrupted`` after that many newly computed fits."""
    rf, tcfg = cfg["random_forest"], cfg["training"]
    cands, shared = rf["candidates"], rf["shared"]
    for c in cands:
        validate_candidate(c)
    validate_shared(shared)
    if len({c["name"] for c in cands}) != len(cands):
        raise InvalidConfiguration("candidate names are not unique")
    base, n_jobs, n_rep = int(tcfg["seed"]), int(tcfg["n_jobs"]), 1 + int(tcfg["robustness_seeds"])
    tol = float(cfg["evaluation"]["probability_tolerance"])
    ident = identifiers or {}
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.shape != (len(y), N_INPUT):
        raise ValueError("design matrix and targets disagree")
    n = len(y)
    fold_of_row = np.full(n, -1)
    for f in folds:
        fold_of_row[np.isin(match_id, f.validation_match_ids)] = f.fold_id
    if (fold_of_row < 0).any():
        raise LeakageError("an eligible row belongs to no validation fold")
    res = NestedResult(np.full((n, K), np.nan), {r: np.full((n, K), np.nan) for r in range(1, n_rep)}, fold_of_row)

    def rows_of(match_ids, purpose, fold_id):
        m = np.isin(match_id, list(match_ids))
        if trace is not None:
            trace.append({"outer_fold": fold_id, "purpose": purpose, "match_ids": frozenset(int(x) for x in np.unique(match_id[m]))})
        return np.flatnonzero(m)

    def fit_and_predict(key, fold_id, tr, ev, cand, seed, keep_forest):
        """Completed fit from its checkpoint, or a new fit (committed atomically)."""
        fdir = ckpt_dir / f"fold{fold_id}" if ckpt_dir is not None else None
        path = fdir / f"{key}.done.npz" if fdir is not None else None
        spec = {**ident, "fit_key": key, "candidate": json.dumps(cand, sort_keys=True), "seed": int(seed), "n_jobs_fit": n_jobs,
                "train_rows_sha256": _rows_sha(tr), "eval_rows_sha256": _rows_sha(ev)}
        if path is not None and path.exists():
            meta, arrays = load_npz_checked(path, spec, key)
            res.resumed_fits += 1
            return meta, arrays, path
        t0 = time.perf_counter()
        model = make_forest(cand, shared, seed, n_jobs)
        model.fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t0
        if not np.array_equal(model.classes_, np.unique(y[tr])):
            raise RuntimeError(f"{key}: classes_ differ from the training labels")
        t1 = time.perf_counter()
        p = canonical_proba(model, X[ev])
        pred_s = time.perf_counter() - t1
        check_proba(p, tol)
        fa = ForestArrays.from_model(model)
        if not np.array_equal(fa.tree_random_state, [e.random_state for e in model.estimators_]):
            raise RuntimeError("per-tree random states not recorded")
        meta = {"identifiers": spec, "candidate": cand, "seed": int(seed), "n_train_rows": int(len(tr)), "n_eval_rows": int(len(ev)),
                "n_train_matches": int(len(np.unique(match_id[tr]))), "bootstrap_sample_size": int(len(tr)),
                "classes": [int(c) for c in model.classes_], "fit_seconds": fit_s, "predict_seconds": pred_s,
                "model_sha256": fa.sha256(), "complexity": fa.complexity(), "maxrss_gb_after_fit": maxrss_gb(),
                "m_try": m_try(cand["max_features"]), "max_features_": int(model.estimators_[0].max_features_)}
        arrays = {"p_true": p[np.arange(len(ev)), y[ev]], "argmax": p.argmax(axis=1).astype(np.int8)}
        if keep_forest:
            ref = fa.predict_proba(X[ev])            # implementation-level identity, recorded per fit
            meta["array_predictor_max_abs_diff"] = float(np.abs(ref - p).max())
            meta["array_predictor_bit_identical"] = bool(np.array_equal(ref, p))
            meta["feature_importance_recomputed_max_abs_diff"] = float(np.abs(impurity_importance(fa) - model.feature_importances_).max())
            meta["pickle_bytes"] = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
            arrays.update({"proba": p, "feature_importances": model.feature_importances_.astype(np.float64), **fa.arrays("forest__")})
        del model
        res.computed_fits += 1
        if path is not None:
            fdir.mkdir(parents=True, exist_ok=True)
            meta["checkpoint_written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            save_npz_atomic(path, meta, arrays)
            meta["checkpoint_bytes"] = path.stat().st_size
        if log:
            log(f"{key}: fit {fit_s:.1f}s, predict {pred_s:.1f}s, nodes/tree {meta['complexity']['nodes_mean']:.0f}, "
                f"rss {meta['maxrss_gb_after_fit']:.2f} GB")
        if stop_after_new_fits is not None and res.computed_fits >= stop_after_new_fits:
            raise Interrupted(f"simulated interruption after {res.computed_fits} new fits")
        return meta, arrays, path

    def record(meta, fold_id, stage, held, extra):
        c = meta["complexity"]
        res.fits.append({"fold_id": fold_id, "stage": stage, "held_inner_fold": held, "candidate": meta["candidate"]["name"],
                         "seed": meta["seed"], "n_train_rows": meta["n_train_rows"], "n_train_matches": meta["n_train_matches"],
                         "bootstrap_sample_size": meta["bootstrap_sample_size"], "n_eval_rows": meta["n_eval_rows"],
                         "fit_seconds": meta["fit_seconds"], "predict_seconds": meta["predict_seconds"],
                         "maxrss_gb_after_fit": meta["maxrss_gb_after_fit"], "model_sha256": meta["model_sha256"],
                         "nodes_mean": c["nodes_mean"], "leaves_mean": c["leaves_mean"], "depth_max": c["depth_max"],
                         "depth_mean": c["depth_mean"], "m_try": meta["m_try"], "max_features_": meta["max_features_"], **extra})

    for f in folds:
        outer_val = set(f.validation_match_ids)
        if set(f.train_match_ids) & outer_val:
            raise LeakageError(f"fold {f.fold_id}: match in training and validation")
        t_fold = time.perf_counter()
        inner = [g for g in folds if g.fold_id != f.fold_id]
        splits = []
        for held in inner:
            itr = [m for g in inner if g is not held for m in g.validation_match_ids]
            if (set(itr) | set(held.validation_match_ids)) & outer_val:
                raise LeakageError(f"fold {f.fold_id}: outer-validation match in an inner set")
            if set(itr) & set(held.validation_match_ids):
                raise LeakageError(f"fold {f.fold_id}: inner-validation match in inner training")
            splits.append((held, itr))
        scores = []
        for ci, cand in enumerate(cands):
            tc = time.perf_counter()
            nll, nll_clip, cnt, zeros, per = 0.0, 0.0, 0, 0, {}
            for held, itr in splits:
                key = f"f{f.fold_id}_inner{held.fold_id}_{cand['name']}_r0"
                tr = rows_of(itr, "inner_train", f.fold_id)
                hv = rows_of(held.validation_match_ids, "inner_validation", f.fold_id)
                meta, arrays, _ = fit_and_predict(key, f.fold_id, tr, hv, cand, derive_seed(base, f.fold_id, held.fold_id + 1, ci, 0), False)
                pt = arrays["p_true"]
                if len(pt) != len(hv) or not np.isfinite(pt).all() or (pt < 0).any() or (pt > 1 + tol).any():
                    raise CheckpointMismatch(f"{key}: stored inner predictions invalid")
                part, part_clip, z = float(nll_rows(pt).sum()), float(clipped_nll_rows(pt).sum()), int((pt == 0).sum())
                nll, nll_clip, cnt, zeros = nll + part, nll_clip + part_clip, cnt + len(hv), zeros + z
                per[held.fold_id] = part / len(hv)
                record(meta, f.fold_id, "inner", held.fold_id, {"inner_validation_log_loss": part / len(hv),
                                                                "inner_validation_true_class_zero_rows": z,
                                                                "inner_validation_log_loss_clipped_sensitivity": part_clip / len(hv)})
            scores.append((round(nll / cnt, 12), ci))
            res.inner_scores.append({"fold_id": f.fold_id, "candidate": cand["name"], "candidate_index": ci,
                                     **{k: v for k, v in cand.items() if k != "name"}, "pooled_inner_log_loss": nll / cnt,
                                     "inner_true_class_zero_rows": zeros, "inner_validation_rows": cnt,
                                     "pooled_inner_log_loss_clipped_sensitivity_not_used": nll_clip / cnt,
                                     **{f"inner{h}_log_loss": v for h, v in per.items()}, "seconds": time.perf_counter() - tc})
            if log:
                log(f"fold {f.fold_id} {cand['name']}: pooled inner log loss {nll / cnt:.6f} ({zeros} true-class zeros)")
        best_score, best_ci = min(scores)
        cand = cands[best_ci]
        selection_seconds = time.perf_counter() - t_fold
        t0 = time.perf_counter()
        tr = rows_of(f.train_match_ids, "outer_train", f.fold_id)
        va = rows_of(f.validation_match_ids, "outer_validation_predict", f.fold_id)
        probas = []
        for rep in range(n_rep):
            key = f"f{f.fold_id}_outer_{cand['name']}_r{rep}"
            meta, arrays, path = fit_and_predict(key, f.fold_id, tr, va, cand, derive_seed(base, f.fold_id, 0, best_ci, rep), True)
            p = arrays["proba"]
            check_proba(p, tol)
            if not np.array_equal(p[np.arange(len(va)), y[va]], arrays["p_true"]):
                raise CheckpointMismatch(f"{key}: stored predictions inconsistent")
            probas.append(p)
            res.forest_paths[(f.fold_id, rep)] = path
            res.importances[(f.fold_id, rep)] = arrays["feature_importances"]
            pt = arrays["p_true"]
            record(meta, f.fold_id, "outer_refit" if rep == 0 else "robustness_refit", -1,
                   {"replicate": rep, "outer_validation_log_loss": float(nll_rows(pt).mean()),
                    "outer_validation_true_class_zero_rows": int((pt == 0).sum()),
                    "array_predictor_bit_identical": meta["array_predictor_bit_identical"],
                    "array_predictor_max_abs_diff": meta["array_predictor_max_abs_diff"],
                    "feature_importance_recomputed_max_abs_diff": meta["feature_importance_recomputed_max_abs_diff"],
                    "pickle_bytes": meta["pickle_bytes"], "checkpoint_bytes": int(path.stat().st_size) if path else None,
                    **{f"cx_{k}": v for k, v in meta["complexity"].items()}})
            if log:
                log(f"fold {f.fold_id} refit {cand['name']} replicate {rep}: outer-validation log loss "
                    f"{float(nll_rows(pt).mean()):.6f} ({int((pt == 0).sum())} true-class zeros)")
        res.proba[va] = probas[0]
        for rep in range(1, n_rep):
            res.proba_replicates[rep][va] = probas[rep]
        res.selected[f.fold_id], res.selected_index[f.fold_id] = cand, best_ci
        res.choices.append({"fold_id": f.fold_id, "candidate": cand["name"], "candidate_index": best_ci, "inner_log_loss": best_score,
                            **{k: v for k, v in cand.items() if k != "name"}, "train_matches": len(f.train_match_ids),
                            "train_rows": int(len(tr)), "bootstrap_sample_size_per_tree": int(len(tr)),
                            "validation_matches": len(f.validation_match_ids), "validation_rows": int(len(va))})
        res.timings.append({"fold_id": f.fold_id, "selection_seconds": selection_seconds, "refit_predict_seconds": time.perf_counter() - t0})
        pt0 = probas[0][np.arange(len(va)), y[va]]
        res.fold_metrics.append({"fold_id": f.fold_id, "log_loss": float(nll_rows(pt0).mean()), "n_rows": int(len(va)),
                                 "true_class_zero_rows": int((pt0 == 0).sum())})
        if ckpt_dir is not None:     # status only: resume uses the per-fit checkpoints
            summary = {"identifiers": ident, "fold_id": f.fold_id, "selected": cand, "choice": res.choices[-1]}
            atomic_write_bytes(ckpt_dir / f"fold{f.fold_id}" / "fold_summary.json", json.dumps(summary, indent=1, default=str).encode())
        if log:
            log(f"fold {f.fold_id}: selected {cand['name']} (inner {best_score}); outer log loss {res.fold_metrics[-1]['log_loss']:.6f}")
    if np.isnan(res.proba).any() or any(np.isnan(p).any() for p in res.proba_replicates.values()):
        raise RuntimeError("rows without prediction")
    return res


# ============================================================================ diagnostics
def _min_or_nan(a: np.ndarray) -> float:
    return float(a.min()) if a.size else float("nan")


def zero_probability_diagnostics(y: np.ndarray, p: np.ndarray, fold_of_row: np.ndarray, model: str) -> pd.DataFrame:
    """Exact zeros, true-class zeros, near-zero true-class probabilities, and the contribution of
    clipped rows to the clipped (sensitivity) log loss; pooled and per fold."""
    out = []
    for fold in [None] + sorted(set(int(f) for f in fold_of_row)):
        s = np.ones(len(y), bool) if fold is None else fold_of_row == fold
        ps, ys = p[s], y[s]
        pt = ps[np.arange(len(ys)), ys]
        clip = clipped_nll_rows(pt)
        zero = pt == 0
        out.append({"model": model, "fold_id": "pooled" if fold is None else fold, "n_rows": int(s.sum()), "dtype": str(p.dtype),
                    "zero_entries": int((ps == 0).sum()), "zero_entry_share": float((ps == 0).mean()),
                    "rows_with_any_zero": int((ps == 0).any(axis=1).sum()), "true_class_zero_rows": int(zero.sum()),
                    "true_class_zero_share": float(zero.mean()),
                    "true_class_zero_by_target": json.dumps({CLASSES[c]: int(v) for c, v in zip(*np.unique(ys[zero], return_counts=True))}),
                    **{f"true_class_p_below_{t:g}": int((pt < t).sum()) for t in (1e-6, 1e-4, 1e-3, 1e-2)},
                    "min_positive_entry": _min_or_nan(ps[ps > 0]), "min_positive_true_class_p": _min_or_nan(pt[pt > 0]),
                    "log_loss_canonical_unclipped": float(nll_rows(pt).mean()),
                    "log_loss_finite_rows_only_not_a_metric": float(nll_rows(pt[~zero]).mean()) if (~zero).any() else float("nan"),
                    "log_loss_clipped_sensitivity": float(clip.mean()),
                    "clipped_rows_contribution_to_clipped_log_loss": float(clip[pt < CLIP_EPS].sum() / len(pt)),
                    "max_abs_row_sum_minus_1": float(np.abs(ps.sum(axis=1) - 1).max())})
    return pd.DataFrame(out)


def clipped_sensitivity(y: np.ndarray, groups: np.ndarray, fold_of_row: np.ndarray, proba: dict[str, np.ndarray],
                        pairs: list[tuple[str, str]], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DESCRIPTIVE sensitivity analysis (researcher decision 2026-11-26), never used for any
    choice: log loss under sklearn 1.9 clipping for every model, pooled / per fold, and paired
    differences with the canonical match bootstrap (same multiplicities: seed 7, 1,000)."""
    ecfg = cfg["evaluation"]
    matches, idx = np.unique(groups, return_inverse=True)
    mult = bootstrap_multiplicities(len(matches), int(ecfg["bootstrap_replicates"]), int(ecfg["bootstrap_seed"]))
    cnt = np.bincount(idx, minlength=len(matches)).astype(float)
    rows, per_match, per_row = [], {}, {}
    for name, p in proba.items():
        pt = p[np.arange(len(y)), y]
        cl, raw = clipped_nll_rows(pt), nll_rows(pt)
        per_row[name] = cl
        per_match[name] = np.bincount(idx, weights=cl, minlength=len(matches))
        rows.append({"model": name, "fold_id": "pooled", "log_loss_clipped": float(cl.mean()), "log_loss_canonical": float(raw.mean()),
                     "rows_affected_by_clipping": int(((pt < CLIP_EPS) | (pt > 1 - CLIP_EPS)).sum())})
        for f in sorted(set(int(v) for v in fold_of_row)):
            s = fold_of_row == f
            rows.append({"model": name, "fold_id": f, "log_loss_clipped": float(cl[s].mean()), "log_loss_canonical": float(raw[s].mean()),
                         "rows_affected_by_clipping": int(((pt[s] < CLIP_EPS) | (pt[s] > 1 - CLIP_EPS)).sum())})
    paired = []
    for m, r in pairs:
        d = per_row[m] - per_row[r]
        boot = (mult @ (per_match[m] - per_match[r])) / (mult @ cnt)
        lo, hi = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
        fd = [float(d[fold_of_row == f].mean()) for f in sorted(set(int(v) for v in fold_of_row))]
        ref = float(per_row[r].mean())
        paired.append({"model": m, "reference": r, "metric": "log_loss_clipped_sensitivity", "model_value": float(per_row[m].mean()),
                       "reference_value": ref, "difference": float(d.mean()), "relative_difference_percent": 100 * float(d.mean()) / ref,
                       "ci_low": float(lo), "ci_high": float(hi), "ci_excludes_zero": bool(lo > 0 or hi < 0),
                       "folds_negative": int(sum(v < 0 for v in fd)), "folds_positive": int(sum(v > 0 for v in fd))})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def current_class_decomposition(y: np.ndarray, cur: np.ndarray, p_model: np.ndarray, p_ref: np.ndarray,
                                model: str, ref: str) -> pd.DataFrame:
    r""":math:`\Delta = \sum_c C_c`, :math:`C_c = (N_c / N)\, \bar\delta_c`, by CURRENT class E_t
    (not the target class); canonical unclipped per-row losses."""
    n = len(y)
    d = nll_rows(p_model[np.arange(n), y]) - nll_rows(p_ref[np.arange(n), y])
    out = []
    for c in range(K):
        s = cur == c
        nc = int(s.sum())
        mean = float(d[s].mean()) if nc else float("nan")
        out.append({"model": model, "reference": ref, "current_class_id": c, "current_class": CLASSES[c], "n_rows": nc,
                    "share_of_rows": nc / n, "mean_difference": mean, "contribution": float(d[s].sum() / n) if nc else 0.0,
                    "model_log_loss": float(nll_rows(p_model[s, y[s]]).mean()) if nc else float("nan"),
                    "reference_log_loss": float(nll_rows(p_ref[s, y[s]]).mean()) if nc else float("nan")})
    t = pd.DataFrame(out)
    t.attrs["total_difference"] = float(d.mean())
    return t


def environment_threads() -> dict:
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: v for k, v in p.items() if k in ("internal_api", "num_threads", "version")} for p in threadpool_info()]
    except Exception:  # threadpoolctl is a scikit-learn dependency; recorded if unavailable
        pools = "threadpoolctl unavailable"
    return {"cpu_count": os.cpu_count(), "threadpools": pools}


__all__ = ["FEATURE_SET", "N_INPUT", "OFFSETS", "WIDTHS", "CLIP_EPS", "design_matrix", "column_position", "derive_seed",
           "validate_candidate", "validate_shared", "m_try", "make_forest", "canonical_proba", "check_proba", "nll_rows",
           "clipped_nll_rows", "ForestArrays", "impurity_importance", "grouped_importance", "save_npz_atomic",
           "load_npz_checked", "run_nested_cv", "NestedResult", "zero_probability_diagnostics", "clipped_sensitivity",
           "current_class_decomposition", "InvalidConfiguration", "Interrupted", "CheckpointMismatch", "PAD"]
