"""Tests for experiment 7 (RF-H5): encoding, bootstrap, Gini, splits, traversal, leaf
probabilities, probability averaging, missing classes, zero probabilities and the canonical
unclipped log loss, nested-CV isolation, adversarial leakage checks, checkpoint / resume,
failure handling, supervisor, configuration and saved results.

Synthetic data throughout; real-data checks run only when local caches / results exist.
Reference quantities (Gini, bootstrap draws, traversal, averaging) are recomputed here with
own code from first principles, not with the module under test."""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sk_log_loss

from src.sequence_models import logistic_h5_experiment as lh
from src.sequence_models import random_forest_h5_experiment as rh
from src.sequence_models.canonical_task import CLASSES, K, build_canonical_table
from src.sequence_models.evaluation_v2 import log_loss_sum
from src.sequence_models.event_history import PAD, HistoryError, HistoryRows, history_ids
from src.sequence_models.splits import FoldAssignment, LeakageError
from src.sequence_models.xgboost_h2_experiment import CheckpointMismatch
from src.utils.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import supervise_random_forest_h5_experiment7 as sup  # noqa: E402

CONFIG = PROJECT_ROOT / "configs" / "random_forest_h5_experiment7_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
SHARED = CFG["random_forest"]["shared"]
SMALL = {**CFG, "training": {**CFG["training"], "n_jobs": 2, "robustness_seeds": 1},
         "random_forest": {**CFG["random_forest"], "candidates": [
             {"name": "s", "n_estimators": 8, "max_depth": 4, "min_samples_leaf": 10, "max_features": "sqrt"},
             {"name": "d", "n_estimators": 8, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.5}]}}
DATASET = PROJECT_ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet"
RESULTS = PROJECT_ROOT / CFG["output_dir"]
C = {c: i for i, c in enumerate(CLASSES)}
EXPECTED_CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed",
                    "Pressure", "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]


def raw_records(match_id, types, period=1, start=0, h360=None):
    out = []
    for j, typ in enumerate(types):
        i = start + j
        out.append({"match_id": match_id, "list_position": i, "index": i + 1, "event_id": f"{match_id}-{i}", "period": period,
                    "timestamp": f"00:00:{j:06.3f}", "t_seconds": float(j), "type": typ,
                    "has_360": True if h360 is None else h360[j], "has_freeze_frame": True if h360 is None else h360[j],
                    "subtype": "Shot Saved" if typ == "Goal Keeper" else None, "outcome": None, "related_events": ""})
    return out


def synthetic(n_matches=15, n_events=400, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for m in range(n_matches):
        s = [int(rng.integers(0, 15)), int(rng.integers(0, 15))]
        for _ in range(n_events - 2):
            s.append((s[-1] + s[-2]) % 15 if rng.random() < 0.7 else int(rng.integers(0, 15)))
        recs += raw_records(m, [CLASSES[c] for c in s], h360=list(rng.random(n_events) > 0.1))
    t = build_canonical_table(pd.DataFrame(recs))
    rows = HistoryRows.from_table(t)
    ids = sorted(set(rows.match_id))
    folds = [FoldAssignment(f, tuple(m for m in ids if m % 5 != f), tuple(m for m in ids if m % 5 == f)) for f in range(5)]
    return t, rows, folds


@pytest.fixture(scope="module")
def synth():
    return synthetic()


@pytest.fixture(scope="module")
def nested(synth):
    _, rows, folds = synth
    trace: list = []
    return rh.run_nested_cv(rh.design_matrix(rows.ctx), rows.match_id, rows.y, folds, SMALL, trace=trace), trace


def tiny(n=800, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 15, (n, 5))
    ids[:, :2] = np.where(rng.random((n, 2)) < 0.1, PAD, ids[:, :2])
    return ids, (ids[:, 3] + ids[:, 4]) % 15


def gini(counts) -> float:                       # own reference: 1 - sum p^2
    c = np.asarray(counts, dtype=float)
    p = c / c.sum()
    return float(1.0 - (p ** 2).sum())


def fit(ids, y, seed=0, **kw):
    cand = {"name": "t", "n_estimators": 10, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", **kw}
    return rh.make_forest(cand, SHARED, seed, 2).fit(rh.design_matrix(ids), y)


# ----------------------------------------------------------------------------- configuration
def test_frozen_configuration():
    assert CFG["feature_set"] == {"name": "RF-H5", "n_previous": 4, "n_columns": 79}
    cands = CFG["random_forest"]["candidates"]
    assert [c["name"] for c in cands] == list("ABCDEFGH")
    assert [(c["max_depth"], c["min_samples_leaf"], c["max_features"]) for c in cands] == [
        (8, 20, "sqrt"), (16, 20, "sqrt"), (None, 20, "sqrt"), (16, 5, "sqrt"), (None, 5, "sqrt"),
        (16, 20, 0.5), (None, 20, 0.5), (None, 50, 1.0)]
    assert {c["n_estimators"] for c in cands} == {200}
    for c in cands:
        rh.validate_candidate(c)
    assert SHARED == rh.REQUIRED_SHARED
    t = CFG["training"]
    assert t["seed"] == 20261123 and t["robustness_seeds"] == 2 and t["predict_n_jobs"] == 1
    e5 = yaml.safe_load((PROJECT_ROOT / CFG["experiment5_config"]).read_text())["evaluation"]
    for k in ("bootstrap_replicates", "bootstrap_seed", "probability_tolerance", "permutation_repeats", "permutation_seed"):
        assert CFG["evaluation"][k] == e5[k]
    assert CFG["evaluation"]["clipped_sensitivity"]["used_for_selection"] is False


def test_invalid_configuration_rejected():
    good = dict(CFG["random_forest"]["candidates"][0])
    for bad in ({**good, "max_features": "log2"}, {**good, "min_samples_leaf": 0.01}, {**good, "n_estimators": 0},
                {**good, "max_depth": 0}, {**good, "extra": 1}, {k: v for k, v in good.items() if k != "name"}):
        with pytest.raises(rh.InvalidConfiguration):
            rh.validate_candidate(bad)
    for bad in ({**SHARED, "oob_score": True}, {**SHARED, "class_weight": "balanced"}, {**SHARED, "bootstrap": False},
                {**SHARED, "max_samples": 0.5}, {**SHARED, "criterion": "entropy"}, {**SHARED, "warm_start": True},
                {**SHARED, "n_jobs": 3}):
        with pytest.raises(rh.InvalidConfiguration):
            rh.validate_shared(bad)
    cfg = {**SMALL, "random_forest": {**SMALL["random_forest"], "candidates": [SMALL["random_forest"]["candidates"][0]] * 2}}
    ids, y = tiny(100)
    with pytest.raises(rh.InvalidConfiguration):
        rh.run_nested_cv(rh.design_matrix(ids), np.arange(100) % 5, y, [], cfg)


def test_seed_derivation_equals_experiment_6b_convention():
    from src.sequence_models import mlp_h5_experiment as mh
    for parts in ((20261123, 0, 1, 3, 0), (20261123, 4, 0, 7, 2)):
        assert rh.derive_seed(*parts) == mh.derive_seed(*parts)
    assert len({rh.derive_seed(20261123, 0, 0, 0, r) for r in range(3)}) == 3


# ----------------------------------------------------------------------------- vocabulary / encoding
def test_canonical_vocabulary_and_class_order():
    assert list(CLASSES) == EXPECTED_CLASSES and K == 15 and PAD == 15
    ids, y = tiny()
    p = rh.canonical_proba(fit(ids, y), rh.design_matrix(ids))
    assert p.shape == (len(ids), 15)


def test_design_matrix_79_columns_five_active_order():
    ids, _ = tiny()
    X = rh.design_matrix(ids)
    assert X.shape == (len(ids), 79) and X.dtype == np.float32
    assert set(np.unique(X)) <= {0.0, 1.0}
    assert (X.sum(axis=1) == 5).all()
    for j, (off, w) in enumerate(zip(rh.OFFSETS, rh.WIDTHS)):
        assert (X[:, off:off + w].sum(axis=1) == 1).all()
        assert np.array_equal(X[:, off:off + w].argmax(axis=1), ids[:, j])        # own one-hot check
    assert np.array_equal(X, lh.encode_sparse(ids).toarray())
    assert list(rh.OFFSETS) == [0, 16, 32, 48, 64] and rh.N_INPUT == 15 + 4 * 16
    assert [rh.column_position(j) for j in (0, 15, 16, 63, 64, 78)] == ["E_{t-4}", "E_{t-4}", "E_{t-3}", "E_{t-1}", "E_t", "E_t"]


def test_design_rejects_invalid_histories():
    ids, _ = tiny(10)
    bad = ids.copy()
    bad[0, 4] = PAD
    with pytest.raises(HistoryError):
        rh.design_matrix(bad)
    bad = ids.copy()
    bad[0, 1] = 16
    with pytest.raises(HistoryError):
        rh.design_matrix(bad)
    with pytest.raises(HistoryError):
        rh.design_matrix(ids[:, :4])


def test_start_padding_and_chronological_order():
    types = ["Pass", "Carry", "Shot", "Goal Keeper", "Clearance", "Pressure", "Duel"]
    t = build_canonical_table(pd.DataFrame(raw_records(1, types) + raw_records(1, ["Block", "Pass", "Carry"], period=2, start=7)))
    h = history_ids(t, 4)
    seq = [C[x] for x in types]
    assert h[0].tolist() == [PAD, PAD, PAD, PAD, seq[0]]
    assert h[2].tolist() == [PAD, PAD, seq[0], seq[1], seq[2]]
    assert h[6].tolist() == seq[2:7]                                  # oldest -> newest, E_t last
    assert h[7].tolist() == [PAD, PAD, PAD, PAD, C["Block"]]          # new period: no cross-period history
    X = rh.design_matrix(h)
    assert X[0, 15] == 1 and X[0, 16 + 15] == 1 and X[0, 64 + seq[0]] == 1


def test_no_ordinal_encoding_class_relabelling_permutes_columns_only():
    ids, y = tiny()
    perm = np.r_[np.random.default_rng(3).permutation(15), 15]          # relabel classes, keep <START>
    X, Xp = rh.design_matrix(ids), rh.design_matrix(perm[ids])
    colmap = np.r_[np.concatenate([o + perm[:16] for o in rh.OFFSETS[:4]]), 64 + perm[:15]]
    assert np.array_equal(Xp[:, colmap], X)                           # a pure column permutation within blocks
    assert fit(ids, y).n_features_in_ == 79


# ----------------------------------------------------------------------------- bootstrap
def test_bootstrap_with_replacement_multiplicities_and_coverage():
    ids, y = tiny(3000)
    m = fit(ids, y, n_estimators=40, max_depth=3)
    shares = []
    for est in m.estimators_:
        draws = np.random.RandomState(est.random_state).randint(0, len(y), len(y))    # own re-draw
        w = np.bincount(draws, minlength=len(y))
        t = est.tree_
        assert w.max() > 1                                                   # with replacement
        assert t.weighted_n_node_samples[0] == len(y) == w.sum()            # m = N_train draws
        assert t.n_node_samples[0] == (w > 0).sum()                         # distinct rows
        root = np.bincount(y, weights=w, minlength=15) / len(y)
        assert np.allclose(t.value[0, 0], root[m.classes_], atol=1e-12)
        shares.append((w > 0).mean())
    assert abs(np.mean(shares) - (1 - np.exp(-1))) < 0.01                   # ~0.632 per tree
    union = np.zeros(len(y), bool)
    for est in m.estimators_:
        union |= np.bincount(np.random.RandomState(est.random_state).randint(0, len(y), len(y)), minlength=len(y)) > 0
    assert union.mean() > 0.99                                               # the forest sees (almost) all rows


def test_min_samples_leaf_counts_distinct_rows_and_value_is_fractions():
    ids, y = tiny(2000)
    m = fit(ids, y, n_estimators=10, min_samples_leaf=7)
    for est in m.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        assert t.n_node_samples[leaf].min() >= 7
        assert (t.weighted_n_node_samples >= t.n_node_samples).all()
        assert np.allclose(t.value.sum(axis=2), 1.0)                         # scikit-learn 1.9: fractions, not counts
        assert est.min_samples_split == 2
    assert rh.m_try("sqrt") == 8 and rh.m_try(0.5) == 39 and rh.m_try(1.0) == 79
    assert fit(ids, y, max_features=0.5).estimators_[0].max_features_ == 39
    assert fit(ids, y).estimators_[0].max_features_ == 8


# ----------------------------------------------------------------------------- Gini / splits
def test_gini_known_distributions():
    assert gini([5, 0, 0]) == 0.0
    assert gini(np.ones(15)) == pytest.approx(14 / 15, abs=1e-15)
    assert gini([1, 1]) == pytest.approx(0.5)
    p = np.array([0.5, 0.3, 0.2])
    assert gini(p) == pytest.approx(float((p * (1 - p)).sum()))
    ids, y = tiny(1500)
    m = fit(ids, y, n_estimators=5)
    for est in m.estimators_:
        t = est.tree_
        assert np.allclose(t.impurity, 1 - (t.value[:, 0, :] ** 2).sum(axis=1), atol=1e-12)
        assert t.impurity.max() <= 14 / 15 + 1e-12


def test_weighted_impurity_reduction_and_binary_split_reconstruction():
    ids, y = tiny(2500, seed=4)
    m = fit(ids, y, n_estimators=6, min_samples_leaf=5)
    X = rh.design_matrix(ids)
    for est in m.estimators_:
        t = est.tree_
        w = np.bincount(np.random.RandomState(est.random_state).randint(0, len(y), len(y)), minlength=len(y)).astype(float)
        node_of = est.decision_path(X)
        internal = np.flatnonzero(t.children_left >= 0)
        assert set(np.unique(t.threshold[internal])) == {0.5}                  # binary one-hot splits
        for a in internal[:25]:
            rows_a = node_of[:, a].toarray().ravel().astype(bool)
            lf, rt = t.children_left[a], t.children_right[a]
            go_left = X[:, t.feature[a]] <= t.threshold[a]
            ca = np.bincount(y[rows_a], weights=w[rows_a], minlength=15)
            cl = np.bincount(y[rows_a & go_left], weights=w[rows_a & go_left], minlength=15)
            cr = np.bincount(y[rows_a & ~go_left], weights=w[rows_a & ~go_left], minlength=15)
            assert np.allclose([ca.sum(), cl.sum(), cr.sum()], t.weighted_n_node_samples[[a, lf, rt]])
            assert np.allclose(t.value[lf, 0], cl[m.classes_] / cl.sum())
            assert [gini(ca), gini(cl), gini(cr)] == pytest.approx(list(t.impurity[[a, lf, rt]]), abs=1e-12)
            dg = gini(ca) - cl.sum() / ca.sum() * gini(cl) - cr.sum() / ca.sum() * gini(cr)
            assert dg >= -1e-12
            assert ((w[rows_a & go_left] > 0).sum(), (w[rows_a & ~go_left] > 0).sum()) == tuple(t.n_node_samples[[lf, rt]])
            assert min(t.n_node_samples[[lf, rt]]) >= 5
    fa = rh.ForestArrays.from_model(m)
    assert np.abs(rh.impurity_importance(fa) - m.feature_importances_).max() < 1e-12


# ----------------------------------------------------------------------------- traversal / leaves / averaging
def test_tree_traversal_and_leaf_probabilities_reconstructed():
    ids, y = tiny(1200)
    m = fit(ids, y, n_estimators=12, min_samples_leaf=3)
    X = rh.design_matrix(ids)
    fa = rh.ForestArrays.from_model(m)
    leaves = fa.leaves(X)
    for b, est in enumerate(m.estimators_):
        assert np.array_equal(leaves[:, b] - fa.tree_offsets[b], est.apply(X))
        assert np.array_equal(fa.value[leaves[:, b]][:, m.classes_], est.predict_proba(X))
    # own scalar traversal of a few rows (separate from ForestArrays.leaves)
    t = m.estimators_[0].tree_
    for i in range(20):
        node = 0
        while t.children_left[node] != -1:
            node = t.children_left[node] if X[i, t.feature[node]] <= t.threshold[node] else t.children_right[node]
        assert node == m.estimators_[0].apply(X[i:i + 1])[0]


def test_probability_averaging_not_hard_voting_and_no_softmax():
    ids, y = tiny(1500, seed=2)
    y = np.where(np.random.default_rng(1).random(len(y)) < 0.4, np.random.default_rng(2).integers(0, 15, len(y)), y)
    m = fit(ids, y, n_estimators=15, min_samples_leaf=10)
    X = rh.design_matrix(ids)
    p = rh.canonical_proba(m, X)
    own = np.mean([e.predict_proba(X) for e in m.estimators_], axis=0)
    assert np.allclose(p, own, atol=1e-15, rtol=0)
    votes = np.mean([np.eye(15)[e.predict(X).astype(int)] for e in m.estimators_], axis=0)
    assert not np.allclose(p, votes)                                       # averaging != voting
    sm = np.exp(own) / np.exp(own).sum(axis=1, keepdims=True)
    assert not np.allclose(p, sm)                                          # no softmax applied
    assert np.array_equal(rh.ForestArrays.from_model(m).predict_proba(X), p)   # bit-identical array predictor


def test_deterministic_argmax_tie_breaking():
    p = np.array([[0.4, 0.4, 0.2] + [0] * 12, [0.1] * 10 + [0] * 5])
    assert p.argmax(axis=1).tolist() == [0, 0]                            # lowest index (canonical metrics.py)
    ids, y = tiny()
    m = fit(ids, y)
    X = rh.design_matrix(ids)
    assert np.array_equal(m.predict(X), m.classes_[rh.canonical_proba(m, X)[:, m.classes_].argmax(axis=1)])


# ----------------------------------------------------------------------------- missing classes / zeros
def test_missing_class_in_training_set_is_column_of_zeros():
    ids, y = tiny()
    y = np.where(y == 7, 8, y)
    m = fit(ids, y)
    p = rh.canonical_proba(m, rh.design_matrix(ids))
    assert 7 not in m.classes_ and p.shape[1] == 15 and (p[:, 7] == 0).all()
    assert np.allclose(p.sum(axis=1), 1)
    for c in m.classes_:
        assert abs(p[:, c].mean() - (y == c).mean()) < 0.05                # class order not permuted


def test_class_missing_from_some_bootstrap_samples():
    ids, y = tiny(500)
    y[0] = 14
    y[1:] = np.where(y[1:] == 14, 13, y[1:])                              # class 14 occurs exactly once
    m = fit(ids, y, n_estimators=30)
    absent = [e for e in m.estimators_ if np.random.RandomState(e.random_state).randint(0, len(y), len(y)).min() > 0
              and 0 not in np.random.RandomState(e.random_state).randint(0, len(y), len(y))]
    assert absent, "fixture must contain trees whose bootstrap lacks row 0"
    for e in absent:
        assert e.tree_.value.shape[2] == 15 and (e.tree_.value[:, 0, 14] == 0).all()
    p = rh.canonical_proba(m, rh.design_matrix(ids))
    assert np.allclose(p.sum(axis=1), 1) and p[0, 14] > 0


def test_zero_probabilities_canonical_unclipped_and_sensitivity():
    p = np.array([[1.0] + [0.0] * 14, [0.5, 0.5] + [0.0] * 13])
    y = np.array([1, 0])
    with np.errstate(all="raise"):
        r = rh.nll_rows(p[np.arange(2), y])
    assert r[0] == np.inf and r[1] == pytest.approx(np.log(2))
    assert log_loss_sum(y, p) == np.inf                                    # canonical evaluator: never clipped
    rh.check_proba(p, 1e-9)                                                # zeros are valid probabilities
    clip = rh.clipped_nll_rows(p[np.arange(2), y])
    assert clip[0] == pytest.approx(-np.log(np.finfo(np.float64).eps))
    assert clip.mean() == pytest.approx(sk_log_loss(y, p, labels=list(range(15))), abs=1e-12)
    d = rh.zero_probability_diagnostics(y, p, np.array([0, 1]), "m")
    pooled = d[d.fold_id == "pooled"].iloc[0]
    assert pooled.true_class_zero_rows == 1 and pooled.zero_entries == 27 and pooled.log_loss_canonical_unclipped == np.inf
    assert pooled.clipped_rows_contribution_to_clipped_log_loss == pytest.approx(clip[0] / 2)


def test_check_proba_rejects_invalid_and_nonfinite():
    ok = np.full((3, 15), 1 / 15)
    rh.check_proba(ok, 1e-9)
    for bad in (ok[:, :14], np.where(np.eye(3, 15) > 0, np.nan, ok), ok - 0.1, ok * 1.01, np.where(np.eye(3, 15) > 0, np.inf, ok)):
        with pytest.raises(ValueError):
            rh.check_proba(bad, 1e-9)


def test_clipped_sensitivity_equals_sklearn_and_is_paired():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 15, n)
    groups = np.repeat(np.arange(30), 20)
    pa = rng.dirichlet(np.ones(15), n)
    pb = pa.copy()
    pb[:5, :] = 0
    pb[np.arange(5), (y[:5] + 1) % 15] = 1.0                               # 5 rows with true-class zero
    fold = groups % 5
    cfg = {"evaluation": {"bootstrap_replicates": 200, "bootstrap_seed": 7}}
    tab, paired = rh.clipped_sensitivity(y, groups, fold, {"a": pa, "b": pb}, [("b", "a")], cfg)
    for name, p in (("a", pa), ("b", pb)):
        v = tab[(tab.model == name) & (tab.fold_id == "pooled")].log_loss_clipped.iloc[0]
        assert v == pytest.approx(sk_log_loss(y, p, labels=list(range(15))), abs=1e-12)
    assert tab[(tab.model == "b") & (tab.fold_id == "pooled")].log_loss_canonical.iloc[0] == np.inf
    row = paired.iloc[0]
    assert row.difference > 0 and row.ci_low <= row.difference <= row.ci_high


def test_current_class_decomposition_sums_to_total():
    rng = np.random.default_rng(1)
    n = 3000
    y, cur = rng.integers(0, 15, n), rng.integers(0, 15, n)
    pa, pb = rng.dirichlet(np.ones(15), n), rng.dirichlet(np.ones(15), n)
    t = rh.current_class_decomposition(y, cur, pa, pb, "a", "b")
    assert t["contribution"].sum() == pytest.approx(t.attrs["total_difference"], abs=1e-12)
    assert t["n_rows"].sum() == n
    s = cur == 8
    assert t.loc[8, "mean_difference"] == pytest.approx(float((-np.log(pa[s, y[s]]) + np.log(pb[s, y[s]])).mean()))


# ----------------------------------------------------------------------------- determinism / sparse / overfit / interactions
def test_seed_determinism_and_n_jobs_independence():
    ids, y = tiny(1500)
    X = rh.design_matrix(ids)
    c = {"name": "t", "n_estimators": 12, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}
    a = rh.ForestArrays.from_model(rh.make_forest(c, SHARED, 11, 1).fit(X, y))
    b = rh.ForestArrays.from_model(rh.make_forest(c, SHARED, 11, 3).fit(X, y))
    d = rh.ForestArrays.from_model(rh.make_forest(c, SHARED, 12, 3).fit(X, y))
    assert a.sha256() == b.sha256() and a.sha256() != d.sha256()


def test_sparse_and_dense_input_give_the_same_forest():
    ids, y = tiny(1500)
    X = rh.design_matrix(ids)
    c = {"name": "t", "n_estimators": 10, "max_depth": 8, "min_samples_leaf": 5, "max_features": "sqrt"}
    md = rh.make_forest(c, SHARED, 3, 2).fit(X, y)
    ms = rh.make_forest(c, SHARED, 3, 2).fit(sp.csc_matrix(X), y)
    pd_, ps = rh.canonical_proba(md, X), rh.canonical_proba(ms, sp.csr_matrix(X))
    assert np.abs(pd_ - ps).max() < 1e-12
    assert rh.ForestArrays.from_model(md).sha256() == rh.ForestArrays.from_model(ms).sha256()


def test_synthetic_overfitting():
    ids, _ = tiny(400, seed=9)
    y = np.random.default_rng(9).integers(0, 15, 400)                     # pure noise: memorisable only
    c = {"name": "o", "n_estimators": 30, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0}
    m = rh.make_forest(c, SHARED, 1, 2).fit(rh.design_matrix(ids), y)
    acc = (rh.canonical_proba(m, rh.design_matrix(ids)).argmax(1) == y).mean()
    assert acc > 0.95


def test_nonlinear_interaction_between_history_positions():
    rng = np.random.default_rng(5)
    n = 4000
    ids = np.column_stack([rng.integers(0, 16, (n, 4)), rng.integers(0, 15, n)])
    a, b = ids[:, 3] == C["Pass"], ids[:, 4] == C["Shot"]
    ids[:, 3] = np.where(rng.random(n) < 0.5, C["Pass"], ids[:, 3])
    ids[:, 4] = np.where(rng.random(n) < 0.5, C["Shot"], ids[:, 4])
    a, b = ids[:, 3] == C["Pass"], ids[:, 4] == C["Shot"]
    y = np.where(a ^ b, C["Goal Keeper"], C["Carry"])                      # XOR of two positions: not additive
    X = rh.design_matrix(ids)
    c = {"name": "x", "n_estimators": 50, "max_depth": None, "min_samples_leaf": 5, "max_features": 0.5}
    tr, te = np.arange(n) < 3000, np.arange(n) >= 3000
    rf = rh.make_forest(c, SHARED, 2, 2).fit(X[tr], y[tr])
    acc_rf = (rf.predict(X[te]) == y[te]).mean()
    lr = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    acc_lr = (lr.predict(X[te]) == y[te]).mean()
    assert acc_rf > 0.99 and acc_lr < 0.75


# ----------------------------------------------------------------------------- nested CV / leakage
def test_nested_cv_structure_selection_and_isolation(nested, synth):
    res, trace = nested
    _, rows, folds = synth
    fits = pd.DataFrame(res.fits)
    assert len(fits) == 5 * 4 * 2 + 5 * 2 and (fits.stage == "inner").sum() == 40
    assert fits["seed"].is_unique
    assert not np.isnan(res.proba).any() and np.allclose(res.proba.sum(1), 1)
    sc = pd.DataFrame(res.inner_scores)
    for c in res.choices:
        s = sc[sc.fold_id == c["fold_id"]]
        assert c["candidate_index"] == min((round(r.pooled_inner_log_loss, 12), r.candidate_index) for r in s.itertuples())[1]
    for f in folds:
        val = set(f.validation_match_ids)
        for t in trace:
            if t["outer_fold"] == f.fold_id and t["purpose"] != "outer_validation_predict":
                assert not t["match_ids"] & val
        ts = [t for t in trace if t["outer_fold"] == f.fold_id]
        for a, b in zip([t for t in ts if t["purpose"] == "inner_train"], [t for t in ts if t["purpose"] == "inner_validation"]):
            assert not a["match_ids"] & b["match_ids"]
        tr = [t for t in ts if t["purpose"] == "outer_train"][0]
        assert tr["match_ids"] == set(f.train_match_ids) & set(rows.match_id)
    assert (fits.bootstrap_sample_size == fits.n_train_rows).all()


def test_forest_only_ever_receives_training_rows(synth, monkeypatch):
    _, rows, folds = synth
    X = rh.design_matrix(rows.ctx)
    seen = []
    orig = rh.make_forest

    def spy(cand, shared, seed, n_jobs):
        m = orig(cand, shared, seed, n_jobs)
        f0 = m.fit

        def fit_(Xt, yt):
            seen.append((Xt.copy(), yt.copy()))
            del m.fit                       # restore the class method (keeps the fitted model picklable)
            return f0(Xt, yt)
        m.fit = fit_
        return m
    monkeypatch.setattr(rh, "make_forest", spy)
    cfg = {**SMALL, "training": {**SMALL["training"], "robustness_seeds": 0},
           "random_forest": {**SMALL["random_forest"], "candidates": SMALL["random_forest"]["candidates"][:1]}}
    rh.run_nested_cv(X, rows.match_id, rows.y, folds[:1] + folds[1:], cfg)
    keys = []
    for f in folds:
        inner = [g for g in folds if g.fold_id != f.fold_id]
        for held in inner:
            keys.append(np.isin(rows.match_id, [m for g in inner if g is not held for m in g.validation_match_ids]))
        keys.append(np.isin(rows.match_id, f.train_match_ids))
    assert len(seen) == len(keys)
    for (Xt, yt), mask in zip(seen, keys):
        assert np.array_equal(Xt, X[mask]) and np.array_equal(yt, rows.y[mask])   # bootstrap pool = permitted rows only


def test_outer_validation_label_mutation_changes_nothing_upstream(synth, nested):
    _, rows, folds = synth
    res0, _ = nested
    y2 = rows.y.copy()
    va = np.isin(rows.match_id, folds[0].validation_match_ids)
    y2[va] = (y2[va] + 5) % 15
    cfg = {**SMALL, "training": {**SMALL["training"], "robustness_seeds": 1}}
    res = rh.run_nested_cv(rh.design_matrix(rows.ctx), rows.match_id, y2, folds, cfg)
    f0 = lambda r: [x for x in r.fits if x["fold_id"] == 0]                    # noqa: E731
    assert [(x["candidate"], x["model_sha256"]) for x in f0(res)] == [(x["candidate"], x["model_sha256"]) for x in f0(res0)]
    assert [s["pooled_inner_log_loss"] for s in res.inner_scores if s["fold_id"] == 0] == \
        [s["pooled_inner_log_loss"] for s in res0.inner_scores if s["fold_id"] == 0]
    assert np.array_equal(res.proba[va], res0.proba[va])                       # predictions depend on x only


def test_future_event_mutation_leaves_earlier_histories_unchanged():
    t, _, _ = synthetic(n_matches=3, n_events=200, seed=3)
    h = history_ids(t, 4)
    t2 = t.copy()
    late = t2["seq_pos"] >= 120
    t2.loc[late, "symbol_id"] = (t2.loc[late, "symbol_id"] + 4) % 15
    h2 = history_ids(t2, 4)
    assert np.array_equal(h2[~late.to_numpy()], h[~late.to_numpy()]) and not np.array_equal(h2, h)


def test_row_permutation_keeps_prediction_alignment():
    ids, y = tiny(1000)
    m = fit(ids, y, n_estimators=10, min_samples_leaf=3)
    fa = rh.ForestArrays.from_model(m)
    perm = np.random.default_rng(0).permutation(len(ids))
    base = fa.predict_proba_ids(ids)
    assert np.array_equal(fa.predict_proba_ids(ids[perm]), base[perm])
    assert np.array_equal(rh.canonical_proba(m, rh.design_matrix(ids[perm])), base[perm])


def test_unassigned_rows_rejected():
    ids, y = tiny(100)
    folds = [FoldAssignment(0, (1,), (0,)), FoldAssignment(1, (0,), (1,))]
    with pytest.raises(LeakageError):
        rh.run_nested_cv(rh.design_matrix(ids), np.arange(100) % 3, y, folds, SMALL)


def test_selection_rule_ties_and_infinite_inner_loss(synth):
    _, rows, folds = synth
    X = rh.design_matrix(rows.ctx)
    base = {**SMALL, "training": {**SMALL["training"], "robustness_seeds": 0}}
    # (a) exact ties: y = E_t, every bootstrap contains every class -> pure leaves, p_true = 1, inner LL = 0
    tie = {**base, "random_forest": {**SMALL["random_forest"], "candidates": [
        {"name": "p", "n_estimators": 3, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        {"name": "q", "n_estimators": 4, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0}]}}
    res = rh.run_nested_cv(X, rows.match_id, rows.ctx[:, 4].copy(), folds, tie)
    assert (pd.DataFrame(res.inner_scores).pooled_inner_log_loss == 0).all()
    assert all(c["candidate_index"] == 0 for c in res.choices)               # ties -> lower candidate index
    # (b) +inf is a valid score: near-unique histories in single-row pure leaves give p_true = 0 on new matches
    rng = np.random.default_rng(0)
    y = np.where(rng.random(len(rows.y)) < 0.5, rows.ctx[:, 4], rng.integers(0, 15, len(rows.y)))
    inf = {**base, "random_forest": {**SMALL["random_forest"], "candidates": [
        {"name": "deep", "n_estimators": 2, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        {"name": "stump", "n_estimators": 20, "max_depth": 2, "min_samples_leaf": 300, "max_features": "sqrt"}]}}
    res = rh.run_nested_cv(X, rows.match_id, y, folds, inf)
    sc = pd.DataFrame(res.inner_scores)
    assert np.isinf(sc[sc.candidate == "deep"].pooled_inner_log_loss).all()
    assert (sc[sc.candidate == "deep"].inner_true_class_zero_rows > 0).all()
    assert np.isfinite(sc[sc.candidate == "stump"].pooled_inner_log_loss).all()
    assert all(c["candidate"] == "stump" for c in res.choices)              # an infinite candidate is never selected


# ----------------------------------------------------------------------------- checkpoints / failures / supervisor
def test_checkpoint_resume_after_interruption_is_bit_identical(synth, nested, tmp_path):
    _, rows, folds = synth
    res0, _ = nested
    X = rh.design_matrix(rows.ctx)
    ident = {"experiment": "t", "config_sha256": "x"}
    with pytest.raises(rh.Interrupted):
        rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, ident, stop_after_new_fits=7)
    assert len(list(tmp_path.rglob("*.done.npz"))) == 7 and not list(tmp_path.rglob("*.tmp-*"))
    res = rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, ident)
    assert res.resumed_fits == 7 and res.computed_fits == 50 - 7
    assert np.array_equal(res.proba, res0.proba) and np.array_equal(res.proba_replicates[1], res0.proba_replicates[1])
    assert [f["model_sha256"] for f in res.fits] == [f["model_sha256"] for f in res0.fits]
    again = rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, ident)
    assert again.computed_fits == 0 and again.resumed_fits == 50                # nothing retrained
    with np.load(next(tmp_path.rglob("*outer*_r0.done.npz")), allow_pickle=False) as z:   # no pickle needed
        fa = rh.ForestArrays.from_arrays(z, "forest__")
        assert fa.n_trees == 8
    with pytest.raises(CheckpointMismatch):
        rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, {**ident, "config_sha256": "other"})


def test_corrupted_checkpoint_is_refused(synth, tmp_path):
    _, rows, folds = synth
    X = rh.design_matrix(rows.ctx)
    with pytest.raises(rh.Interrupted):
        rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, {"e": 1}, stop_after_new_fits=1)
    f = next(tmp_path.rglob("*.done.npz"))
    f.write_bytes(f.read_bytes()[:100])
    with pytest.raises(CheckpointMismatch):
        rh.run_nested_cv(X, rows.match_id, rows.y, folds, SMALL, tmp_path, {"e": 1})


def test_failure_in_a_tree_building_thread_propagates(synth, tmp_path, monkeypatch):
    _, rows, folds = synth
    from sklearn.tree import DecisionTreeClassifier
    orig = DecisionTreeClassifier._fit
    calls = {"n": 0}

    def boom(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 12:                                                   # inside the 2nd fit's thread pool
            calls["thread"] = threading.current_thread().name
            raise MemoryError("simulated worker failure")
        return orig(self, *a, **k)
    monkeypatch.setattr(DecisionTreeClassifier, "_fit", boom)
    with pytest.raises(MemoryError):
        rh.run_nested_cv(rh.design_matrix(rows.ctx), rows.match_id, rows.y, folds, SMALL, tmp_path, {"e": 1})
    assert calls["thread"] != threading.main_thread().name                    # raised in a tree-building thread
    assert len(list(tmp_path.rglob("*.done.npz"))) == 1                       # only the completed 1st fit is committed


def test_supervisor_stages_failure_restart_and_completion(tmp_path):
    st = {"stages": []}
    ok = sup.run_stages([("experiment", [sys.executable, "-c", "import sys; sys.exit(2)"], tmp_path / "a.log")], st, tmp_path / "s.json")
    assert not ok and [s["exit_code"] for s in st["stages"]] == [2]           # ordinary failure: no retry
    flag = tmp_path / "flag"
    code = (f"import os, signal, pathlib; p = pathlib.Path({str(flag)!r})\n"
            "if not p.exists():\n    p.write_text('1'); os.kill(os.getpid(), signal.SIGKILL)")
    st = {"stages": []}
    ok = sup.run_stages([("experiment", [sys.executable, "-c", code], tmp_path / "b.log"),
                         ("independent_audit", [sys.executable, "-c", "pass"], tmp_path / "c.log")], st, tmp_path / "s.json")
    assert ok and [(s["stage"], s["exit_code"]) for s in st["stages"]] == [("experiment", -9), ("experiment", 0), ("independent_audit", 0)]
    st = {"stages": []}
    ok = sup.run_stages([("experiment", [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
                          tmp_path / "d.log")], st, tmp_path / "s.json", max_restarts=2)
    assert not ok and len(st["stages"]) == 3                                  # bounded restarts
    st = {"stages": []}
    ok = sup.run_stages([("experiment", [sys.executable, "-c", "pass"], tmp_path / "e.log"),
                         ("independent_audit", [sys.executable, "-c", "import sys; sys.exit(1)"], tmp_path / "f.log")],
                        st, tmp_path / "s.json")
    assert not ok                                                             # failed audit -> not completed
    assert json.loads((tmp_path / "s.json").read_text())["stages"][-1]["exit_code"] == 1


def test_runner_refuses_duplicate_process():
    art = PROJECT_ROOT / CFG["artefact_dir"]
    art.mkdir(parents=True, exist_ok=True)
    with open(art / "runner_smoke.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/run_random_forest_h5_experiment7.py"), "--smoke"],
                           cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 3 and "refusing to start a duplicate" in r.stderr


def test_npz_checkpoint_identifier_checks(tmp_path):
    p = tmp_path / "x.done.npz"
    rh.save_npz_atomic(p, {"identifiers": {"a": 1}}, {"v": np.arange(3)})
    meta, arr = rh.load_npz_checked(p, {"a": 1}, "x")
    assert np.array_equal(arr["v"], np.arange(3))
    with pytest.raises(CheckpointMismatch):
        rh.load_npz_checked(p, {"a": 2}, "x")
    obj = tmp_path / "o.done.npz"
    np.savez(obj, __meta__=np.array(json.dumps({"identifiers": {"a": 1}})), bad=np.array([object()], dtype=object))
    with pytest.raises(CheckpointMismatch):                                   # object arrays (pickle) refused
        rh.load_npz_checked(obj, {"a": 1}, "o")


# ----------------------------------------------------------------------------- real data / results (when available)
@pytest.mark.skipif(not DATASET.exists(), reason="canonical dataset cache not available")
def test_real_design_matrix_matches_history():
    t = pd.read_parquet(DATASET)
    tb = t[t["tier"] == "tier_b"].reset_index(drop=True)
    rows = HistoryRows.from_table(tb)
    X = rh.design_matrix(rows.ctx)
    assert X.shape == (690_147, 79) and (X.sum(axis=1) == 5).all()
    assert len(set(rows.match_id)) == 304 and np.bincount(rows.y, minlength=15)[C["Shot"]] == 7_212


@pytest.mark.skipif(not RESULTS.exists(), reason="experiment 7 results not available")
def test_saved_results_integrity():
    ia = pd.read_csv(RESULTS / "integrity_audit.csv")
    assert not (ia["result"] == "FAIL").any()
    mc = pd.read_csv(RESULTS / "model_comparison.csv").set_index("model")
    assert mc.at["RF-H5", "n_rows"] == 690_147 and mc.at["RF-H5", "n_matches"] == 304
    cs = json.loads((RESULTS / "checksums.json").read_text())
    from src.sequence_models.experiment import sha256_file
    assert all(sha256_file(RESULTS / k) == v for k, v in cs.items())


# ----------------------------------------------------------------------------- audit-code regressions (found in the first audit run)
def test_verifier_equality_predicate_handles_nan_inf_and_csv_roundtrip():
    import verify_random_forest_h5_experiment7 as ver
    assert ver.close(float("nan"), float("nan")) and not ver.close(float("nan"), 1.0)   # both undefined -> agree
    assert ver.close(np.inf, np.inf) and not ver.close(np.inf, -np.inf) and not ver.close(np.inf, 1.0)
    assert ver.close(1.1724291559682507e-07, 1.1724291559682506e-07, 0.0, 1e-12)        # last-ULP CSV round-trip
    assert not ver.close(1.17e-07, 1.18e-07, 0.0, 1e-12)


def test_masked_bootstrap_zero_times_inf_is_zero():
    import verify_random_forest_h5_experiment7 as ver
    S, nm = np.array([1.0, np.inf, 2.0]), np.array([10.0, 10.0, 10.0])
    mult = np.array([[1, 0, 2], [0, 1, 2], [3, 0, 0]], dtype=float)
    with np.errstate(invalid="ignore"):
        plain = (mult @ S) / (mult @ nm)
    assert np.isnan(plain[0]) and np.isinf(plain[1])                     # the matrix product: 0 * inf = NaN
    m = ver.masked_bootstrap(mult, S, nm)
    assert m[0] == pytest.approx(5 / 30) and np.isinf(m[1]) and m[2] == pytest.approx(0.1)


def test_percentile_with_infinite_order_statistics():
    import verify_random_forest_h5_experiment7 as ver
    x = np.r_[np.arange(10.0), np.full(90, np.inf)]
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.percentile(x, 97.5))                         # numpy: inf - inf in the interpolation
    assert ver.percentile_inf(x, 97.5) == np.inf
    assert ver.percentile_inf(x, 2.5) == pytest.approx(np.percentile(x, 2.5))
    y = np.random.default_rng(0).random(1000)
    assert ver.percentile_inf(y, 2.5) == pytest.approx(np.percentile(y, 2.5), abs=1e-15)


def test_final_audit_quantile_and_zero_row_traversal():
    import final_audit_experiment7 as fa
    x = np.r_[np.linspace(0, 1, 149), np.full(851, np.inf)]                     # the observed 149 / 851 split
    assert np.isfinite(fa.lin_quantile(x, 0.025)) and fa.lin_quantile(x, 0.975) == np.inf
    y = np.random.default_rng(1).random(500)
    assert fa.lin_quantile(y, 0.3) == pytest.approx(np.quantile(y, 0.3), abs=1e-15)
    ids, yy = tiny(600)
    m = fit(ids, yy, n_estimators=7, min_samples_leaf=3)
    arr = {f"forest__{k}": v for k, v in rh.ForestArrays.from_model(m).arrays().items()}
    X = rh.design_matrix(ids[:5])
    for r in range(5):                                                         # own scalar traversal = sklearn
        assert np.array_equal(fa.leaf_values(arr, X[r]).mean(axis=0), rh.canonical_proba(m, X[r:r + 1])[0])
