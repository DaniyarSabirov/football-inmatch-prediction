"""Reference tests for src/experiment11/markov_smoothing.py (F3)."""
from __future__ import annotations

import numpy as np
import pytest

from src.experiment11.markov_smoothing import InterpolatedChain

K = 15


def _toy():
    # H1 windows (current event only); 10 rows of e_t = 0 (6 x class 1, 4 x class 8), 5 rows of e_t = 2 (class 1)
    H = np.array([[0]] * 10 + [[2]] * 5)
    y = np.array([1] * 6 + [8] * 4 + [1] * 5)
    return H, y


def test_hd_hand_calculation():
    H, y = _toy()
    beta = 2.0
    m = InterpolatedChain("hd", beta).fit(H, None, y)
    n = np.bincount(y, minlength=K).astype(float)
    p0 = (n + beta / K) / (n.sum() + beta)
    c = np.zeros(K); c[1], c[8] = 6, 4
    exp = (c + beta * p0) / (10 + beta)
    p = m.predict_proba(np.array([[0], [7]]), None)
    assert np.allclose(p[0], exp)
    assert np.allclose(p[1], p0)                       # unseen context -> lower level
    assert np.allclose(p.sum(1), 1) and (p > 0).all()


def test_hd_limits():
    H, y = _toy()
    big = InterpolatedChain("hd", 1e12).fit(H, None, y).predict_proba(np.array([[0]]), None)[0]
    # beta -> inf: every level collapses to its base, and the base p_0 = (N_k + beta/K)/(N + beta) to uniform
    assert np.allclose(big, np.full(K, 1 / K), atol=1e-6)
    small = InterpolatedChain("hd", 1e-9).fit(H, None, y).predict_proba(np.array([[0]]), None)[0]
    assert small[1] == pytest.approx(0.6, abs=1e-6) and small[8] == pytest.approx(0.4, abs=1e-6)


def test_ad_hand_calculation_and_normalisation():
    H, y = _toy()
    d = 0.5
    m = InterpolatedChain("ad", d).fit(H, None, y)
    n = np.bincount(y, minlength=K).astype(float)
    p0 = (n + 1) / (n.sum() + K)
    c = np.zeros(K); c[1], c[8] = 6, 4
    exp = (np.maximum(c - d, 0) + d * 2 * p0) / 10
    p = m.predict_proba(np.array([[0]]), None)[0]
    assert np.allclose(p, exp) and p.sum() == pytest.approx(1.0)


def test_state_levels_and_positivity():
    rng = np.random.default_rng(0)
    H = rng.integers(0, 15, size=(3000, 5))
    H[:, :2][rng.random((3000, 2)) < 0.1] = 15
    q = rng.integers(0, 6, 3000)
    y = rng.integers(0, K, 3000)
    for method, par in (("hd", 5.0), ("ad", 0.7)):
        p = InterpolatedChain(method, par, 6).fit(H[:2000], q[:2000], y[:2000]).predict_proba(H[2000:], q[2000:])
        assert (p > 0).all() and np.allclose(p.sum(1), 1)
