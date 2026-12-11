"""Level-2 checks of the unified-benchmark model families and windows on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB as SkCNB

from src.sequence_models import canonical_baselines as cb
from src.sequence_models.event_history import PAD, history_ids
from src.unified_benchmark import fast_models as fm
from src.unified_benchmark import trainers as T
from src.unified_benchmark.registry import FEATURES, K


def synth(n=3000, w=5, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 15, (n, w))
    for lag in range(1, w):
        ids[rng.random(n) < 0.03 * lag, :w - lag] = PAD
    y = (ids[:, -1] + rng.integers(0, 3, n)) % K
    y[:K] = np.arange(K)
    return ids, y


def test_windows_respect_sequence_boundaries_and_padding():
    t = pd.DataFrame({"sequence_id": ["a"] * 3 + ["b"] * 2, "seq_pos": [0, 1, 2, 0, 1], "symbol_id": [0, 1, 2, 3, 4]})
    h = history_ids(t, 4)
    assert h.tolist() == [[PAD] * 4 + [0], [PAD] * 3 + [0, 1], [PAD] * 2 + [0, 1, 2], [PAD] * 4 + [3], [PAD] * 3 + [3, 4]]
    assert FEATURES["H1"].one_hot_width == 15 and FEATURES["H2"].one_hot_width == 31 and FEATURES["H5"].one_hot_width == 79


def test_repeated_sequences_give_identical_windows():
    t = pd.DataFrame({"sequence_id": ["a"] * 4 + ["b"] * 4, "seq_pos": [0, 1, 2, 3] * 2, "symbol_id": [5, 0, 0, 1] * 2})
    h = history_ids(t, 1)
    assert np.array_equal(h[:4], h[4:])


def test_categorical_nb_equals_sklearn():
    ids, y = synth()
    for a in (0.01, 1.0, 10.0):
        mine = fm.CategoricalNB(a).fit(ids, y).predict_proba(ids)
        sk = SkCNB(alpha=a, min_categories=[16] * 4 + [15]).fit(ids, y)
        assert np.allclose(mine, sk.predict_proba(ids), rtol=1e-10, atol=1e-13)
        assert np.array_equal(sk.classes_, np.arange(K))


def test_nb_on_h1_is_a_smoothed_markov1():
    ids, y = synth(w=1)
    a = 0.5
    nb = fm.CategoricalNB(a).fit(ids, y).predict_proba(np.arange(15)[:, None])
    c = np.zeros((15, K))
    np.add.at(c, (ids[:, 0], y), 1)
    nk = c.sum(0)
    manual = nk * (c + a) / (nk + 15 * a)
    assert np.allclose(nb, manual / manual.sum(1, keepdims=True))


def test_markov_h1_equals_historical_markov1_and_h2_historical_rule_equals_markov2():
    ids, y = synth(w=2, seed=3)
    r = cb.Rows(np.zeros(len(y)), ids[:, 1], np.where(ids[:, 0] == PAD, -1, ids[:, 0]), y)
    m = np.ones(len(y), bool)
    for a in (0.1, 1.0):
        h1 = fm.MarkovBackoff(a, 20).fit(ids[:, 1:], y).predict_proba(ids[:, 1:])
        assert np.array_equal(h1, cb.markov1_table(cb.counts1(r, m), a)[r.cur])
        h2 = fm.MarkovBackoff(a, 20, start_symbol=False).fit(ids, y).predict_proba(ids)
        ref = cb.markov2_predict(cb.counts1(r, m), cb.counts2(r, m), a, 20, r.cur, r.prev)
        assert np.allclose(h2, ref, rtol=0, atol=1e-15)


def test_markov_unseen_context_backs_off_and_rows_normalised():
    ids, y = synth(w=5, seed=5)
    mk = fm.MarkovBackoff(0.3, 20).fit(ids, y)
    new = np.array([[14, 14, 14, 14, 14]])
    p = mk.predict_proba(new)
    assert np.allclose(p.sum(1), 1) and mk.level_used[0] < 5
    assert np.allclose(p, mk.t1[[14]]) or mk.level_used[0] > 1


def test_mlr_is_softmax_of_linear_logits_and_cells_equal_rows():
    ids, y = synth(800, w=2, seed=2)
    m = fm.MLR(1.0).fit(ids, y)
    from src.sequence_models.event_history import encode
    x, _ = encode(ids)
    z = x @ m.est.coef_.T + m.est.intercept_
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    assert m.est.coef_.shape == (K, 31) and np.allclose(m.predict_proba(ids), p, atol=1e-12)
    from sklearn.linear_model import LogisticRegression
    row = LogisticRegression(C=1.0, l1_ratio=0.0, solver="newton-cholesky", max_iter=500, tol=1e-10).fit(x.astype(float), y)
    assert np.allclose(row.predict_proba(x.astype(float)), p, atol=1e-7)


def test_unseen_window_categories_are_handled():
    ids, y = synth(w=2, seed=7)
    tr = ids[:, 0] != 3                     # previous class 3 never seen in training
    for model in (fm.CategoricalNB(1.0), fm.MarkovBackoff(1.0), fm.MLR(1.0)):
        p = model.fit(ids[tr], y[tr]).predict_proba(ids[~tr])
        assert np.isfinite(p).all() and (p > 0).all() and np.allclose(p.sum(1), 1)


def test_generic_mlp_column_indices_match_one_hot_layout():
    from src.sequence_models.event_history import encode
    ids, _ = synth(50, w=5)
    x, _ = encode(ids)
    cols = T.column_indices(ids)
    assert np.array_equal(np.sort(np.flatnonzero(x[0])), np.sort(cols[0]))
    with pytest.raises(Exception):
        T.column_indices(np.array([[0, PAD]]))
