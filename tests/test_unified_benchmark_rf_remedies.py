"""Tests of the Random Forest zero-probability remedies (scripts/unified_benchmark/rf_remedies.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("rf_remedies", ROOT / "scripts/unified_benchmark/rf_remedies.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)

K = 15


def forest(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(600, 6)).astype(np.float32)
    y = ((X[:, 0] * 3 + X[:, 1] * 2).astype(np.int64) + rng.integers(0, 3, 600)) % K   # few classes per leaf
    y[:K] = np.arange(K)                                                # every class present in training
    m = RandomForestClassifier(n_estimators=7, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(X, y)
    return m, X, y


def test_unsmoothed_leaf_average_equals_predict_proba():
    m, X, _ = forest()
    sm, raw = rr.leaf_smoothed(m, X[:50], {"uniform": np.full(K, 1 / K)}, [1.0])
    assert np.allclose(raw, m.predict_proba(X[:50]), atol=1e-12)
    assert (raw == 0).any()                                             # the synthetic forest does produce exact zeros


def test_dirichlet_smoothing_limits_and_positivity():
    m, X, y = forest(1)
    pi = np.bincount(y, minlength=K) / len(y)
    sm, raw = rr.leaf_smoothed(m, X[:50], {"prior": pi}, [1e-9, 1.0, 1e9])
    assert np.allclose(sm[("prior", 1e-9)], raw, atol=1e-7)                 # a -> 0: unsmoothed forest
    assert np.allclose(sm[("prior", 1e9)], np.tile(pi, (50, 1)), atol=1e-6)  # a -> inf: the centre
    q = sm[("prior", 1.0)]
    assert (q > 0).all() and np.allclose(q.sum(1), 1.0)


def test_laplace_matches_manual_single_tree_computation():
    m, X, _ = forest(2)
    x = X[:5]
    sm, _ = rr.leaf_smoothed(m, x, {"uniform": np.full(K, 1 / K)}, [float(K)])
    manual = np.zeros((5, K))
    for est in m.estimators_:
        t = est.tree_
        leaf = est.apply(x)
        frac = np.zeros((t.node_count, K))
        frac[:, m.classes_] = t.value[:, 0, :]
        n = t.weighted_n_node_samples[leaf]
        manual += (frac[leaf] * n[:, None] + 1.0) / (n[:, None] + K)         # add-one per class
    assert np.allclose(sm[("uniform", float(K))], manual / len(m.estimators_), atol=1e-12)


def test_mixture_remedy_is_a_distribution_with_floor():
    p = np.zeros((3, K))
    p[:, 0] = 1.0
    lam = 1e-6
    q = (1 - lam) * p + lam / K
    assert np.allclose(q.sum(1), 1.0) and q.min() == lam / K
