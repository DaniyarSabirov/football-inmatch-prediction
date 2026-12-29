"""Experiment 11: mathematical reference tests of the model families and of the imbalance-related identities.

Each test compares an implementation with an independent hand calculation or a closed-form identity:
  * MARKOV hard back-off (fast_models.MarkovBackoff) against hand counts;
  * categorical NB (fast_models.CategoricalNB) against scikit-learn CategoricalNB;
  * torch weighted cross-entropy normalisation (sum w_y CE / sum w_y, not / B);
  * scikit-learn LogisticRegression: scaling all sample weights by c at fixed C equals C -> cC (so class weights
    must be normalised to mean 1 to keep the penalty comparable);
  * saturated (H1-type) model under class weights: weighted MLE q(c|a) = w_c n_ac / sum_k w_k n_ak exactly, and
    prior correction q / w recovers the unweighted MLE (the theoretical basis of 'prior correction');
  * the experiment-11 class-weight rule (mean weight 1 over the training rows);
  * the bootstrap macro-F1 helper equals the metric module.
"""
from __future__ import annotations

import numpy as np
import pytest

K = 15


def test_markov_backoff_hand_counts():
    from src.unified_benchmark.fast_models import MarkovBackoff
    rng = np.random.default_rng(0)
    # H2 windows (e_{t-1}, e_t) with PAD = 15; a frequent context and a rare one
    ids = np.array([[3, 0]] * 30 + [[4, 0]] * 5 + [[15, 1]] * 25)
    y = np.array([1] * 20 + [8] * 10 + [8] * 5 + [0] * 25)
    alpha = 0.5
    m = MarkovBackoff(alpha, min_count=20).fit(ids, y)
    p = m.predict_proba(np.array([[3, 0], [4, 0], [15, 1], [7, 2]]))
    # (3,0): 30 rows >= 20 -> own table
    exp_30 = np.full(K, alpha); exp_30[1] += 20; exp_30[8] += 10
    assert np.allclose(p[0], exp_30 / (30 + K * alpha))
    # (4,0): 5 rows < 20 -> first-order table of e_t = 0 (35 rows: 20x1, 15x8)
    exp_0 = np.full(K, alpha); exp_0[1] += 20; exp_0[8] += 15
    assert np.allclose(p[1], exp_0 / (35 + K * alpha))
    # (PAD,1): 25 rows -> own table (START is an ordinary context symbol)
    exp_p1 = np.full(K, alpha); exp_p1[0] += 25
    assert np.allclose(p[2], exp_p1 / (25 + K * alpha))
    # unseen e_t = 2 -> smoothed class frequencies
    freq = np.bincount(y, minlength=K) + alpha
    assert np.allclose(p[3], freq / freq.sum())
    assert (p > 0).all() and np.allclose(p.sum(1), 1)
    del rng


def test_categorical_nb_equals_sklearn():
    from sklearn.naive_bayes import CategoricalNB as SKNB
    from src.unified_benchmark.fast_models import CategoricalNB
    rng = np.random.default_rng(1)
    n = 3000
    ids = np.c_[rng.integers(0, 16, n), rng.integers(0, 16, n), rng.integers(0, 15, n)]
    y = rng.integers(0, K, n)
    ours = CategoricalNB(0.3).fit(ids, y).predict_proba(ids)
    sk = SKNB(alpha=0.3, min_categories=[16, 16, 15], fit_prior=True).fit(ids, y).predict_proba(ids)
    assert np.abs(ours - sk).max() < 1e-12


def test_torch_weighted_cross_entropy_normalisation():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    z = torch.randn(64, K, generator=g, dtype=torch.float64)
    yy = torch.randint(0, K, (64,), generator=g)
    w = torch.rand(K, generator=g, dtype=torch.float64) + 0.1
    ce = -z.log_softmax(1)[torch.arange(64), yy]
    ref = (w[yy] * ce).sum() / w[yy].sum()                  # NOT divided by the batch size
    assert torch.allclose(F.cross_entropy(z, yy, weight=w), ref)
    assert not torch.allclose(F.cross_entropy(z, yy, weight=w), (w[yy] * ce).mean())


def test_sklearn_sample_weight_scale_equals_C_scale():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 4))
    y = rng.integers(0, 3, 600)
    sw = rng.uniform(0.5, 2.0, 600)
    a = LogisticRegression(C=0.5, tol=1e-12, max_iter=10000).fit(X, y, sample_weight=3.0 * sw)
    b = LogisticRegression(C=1.5, tol=1e-12, max_iter=10000).fit(X, y, sample_weight=sw)
    assert np.abs(a.coef_ - b.coef_).max() < 1e-6


def test_weighted_saturated_model_is_a_prior_shift_and_prior_correction_inverts_it():
    """Saturated categorical model p(c|a) (one free distribution per context a). Weighted MLE of
    sum_i w_{y_i} log q(y_i|a_i): q(c|a) = w_c n_ac / sum_k w_k n_ak; q / w renormalised = n_ac / n_a."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    A, Kc = 4, 3
    a = rng.integers(0, A, 5000)
    pa = rng.dirichlet(np.ones(Kc) * 2, size=A)
    y = np.array([rng.choice(Kc, p=pa[i]) for i in a])
    w = np.array([1.0, 3.0, 7.0])
    X = np.eye(A)[a]
    m = LogisticRegression(C=1e8, tol=1e-12, max_iter=100000).fit(X, y, sample_weight=w[y])
    q = m.predict_proba(np.eye(A))
    n = np.zeros((A, Kc))
    np.add.at(n, (a, y), 1)
    q_ref = (n * w) / (n * w).sum(1, keepdims=True)
    assert np.abs(q - q_ref).max() < 1e-5
    corr = q / w
    corr /= corr.sum(1, keepdims=True)
    assert np.abs(corr - n / n.sum(1, keepdims=True)).max() < 1e-5


def test_experiment11_class_weights_mean_one():
    from src.experiment11.pilot_neural import class_weights
    rng = np.random.default_rng(4)
    y = rng.choice(K, size=20000, p=np.r_[0.4, 0.33, np.full(13, 0.27 / 13)])
    for gamma in (0.0, 0.5, 1.0):
        w = class_weights(y, gamma)
        assert w[y].mean() == pytest.approx(1.0)
        if gamma == 0.0:
            assert np.allclose(w, 1.0)
    w1 = class_weights(y, 1.0)
    n = np.bincount(y, minlength=K)
    assert np.allclose(w1 * n, (w1 * n)[0])                 # gamma = 1: every class has the same total weight


def test_bootstrap_macro_f1_equals_metric_module():
    from src.experiment11 import bootstrap as BS
    from src.experiment11 import metrics as MX
    rng = np.random.default_rng(5)
    y, yhat = rng.integers(0, K, 1000), rng.integers(0, 4, 1000)
    cm = MX.confusion(y, yhat, K).astype(float)
    assert BS.macro_f1_from_cm(cm) == pytest.approx(MX.prf(cm.astype(int))["macro_f1"])
