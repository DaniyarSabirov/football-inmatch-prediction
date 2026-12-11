"""Tests of experiment 9 (registry, adapted models, numerics, leakage guards, checkpoints)."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.unified_spatial_experiment9 import registry as R  # noqa: E402
from src.unified_spatial_experiment9 import models_count as MC  # noqa: E402
from src.unified_benchmark.fast_models import CategoricalNB, MarkovBackoff  # noqa: E402

K = 15


# ====================================================================== registry
def test_feature_matrix_has_31_registered_configurations():
    fc = R.feature_configurations()
    assert len(fc) == 31
    cats = {}
    for c in fc.values():
        cats[c.category] = cats.get(c.category, 0) + 1
    assert cats == {"history only": 3, "spatial only": 7, "history + single group": 15, "history + complete spatial": 6}
    assert {"H1", "H2", "H5", "S-GEO+S-VIS", "H5+S-GEO+S-VIS", "H2+S-DIRECTIONAL"} <= set(fc)


def test_sgeo_is_union_of_geometry_groups_and_total_is_50():
    from src.spatial_experiment8.registry import columns_of
    geo = columns_of(["S-GEO"])
    assert geo == [c for g in R.GEO_GROUPS for c in columns_of([g])] or sorted(geo) == sorted(
        sum((columns_of([g]) for g in R.GEO_GROUPS), []))
    assert len(geo) == 40 and len(columns_of(["S-VIS"])) == 10 and len(columns_of(["S-GEO", "S-VIS"])) == 50
    assert not set(geo) & set(columns_of(["S-VIS"]))


def test_compatibility_counts_and_reasons():
    import pandas as pd
    d = pd.DataFrame(R.coverage_cells())
    cont = d[d.matrix == "continuous"].groupby("variant").applicable.sum()
    for v in ("MLR", "XGB", "MLP", "RF-orig", "RF-mix", "HNB-hist", "HNB-gauss", "HNB-hist-T", "HNB-gauss-T"):
        assert cont[v] == 31, v
    assert cont["LSTM"] == 24 and cont["FusionHead"] == 7
    assert cont["MARKOV"] == 3 and cont["NB"] == 3 and cont["FREQ"] == 1   # FREQ: only the no-input cell
    assert (d[~d.applicable].reason_not_applicable.str.len() > 0).all()    # every non-applicable cell has a reason
    disc = d[d.matrix == "S-DISC"].groupby("variant").applicable.sum()
    assert disc["SMARKOV"] == 12 and disc["HMM"] == 3


def test_new_feature_configuration_cannot_silently_disappear():
    cfg = R.load_config()
    cfg = json.loads(json.dumps(cfg))
    cfg["feature_matrix"]["windows"] = [1, 2, 5, 10]               # a future window
    cfg["feature_matrix"]["single_groups"].append("S-VIS")          # duplicate entry is idempotent
    fc = R.feature_configurations(cfg)
    assert "H10" in fc and "H10+S-GEO+S-VIS" in fc
    cells = R.coverage_cells(cfg)
    for v in ("MLP", "LSTM", "RF-mix", "XGB", "MLR", "HNB-hist"):
        assert any(c["variant"] == v and c["feature_configuration"] == "H10+S-GEO" and c["applicable"] for c in cells)


def test_temporal_dimension_is_reserved_and_not_applicable_today():
    fc = R.FeatureConfig("H5+T-GAP", 5, (), temporal=("T-GAP",))
    assert not R.compatibility(R.VARIANTS["XGB"], fc)[0]


def test_frequency_has_no_spatial_version():
    for fc in R.feature_configurations().values():
        assert not R.compatibility(R.VARIANTS["FREQ"], fc)[0]


# ====================================================================== hybrid naive Bayes
def _toy(n=3000, seed=0, d_cont=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    H = np.column_stack([rng.integers(0, 16, n), rng.integers(0, 16, n), (y + rng.integers(0, 3, n)) % K])
    S = rng.normal(size=(n, d_cont)) + y[:, None] * 0.1
    S[rng.random(S.shape) < 0.1] = np.nan
    return H, S, y


def test_hnb_history_only_equals_categorical_nb_and_sklearn():
    from sklearn.naive_bayes import CategoricalNB as SKNB
    H, _, y = _toy()
    for alpha in (0.1, 1.0):
        a = MC.HybridNB(alpha, []).fit(H, np.zeros((len(y), 0)), y).predict_proba(H, np.zeros((len(y), 0)))
        b = CategoricalNB(alpha).fit(H, y).predict_proba(H)
        np.testing.assert_allclose(a, b, atol=1e-12)
        sk = SKNB(alpha=alpha, min_categories=[16, 16, 15]).fit(H, y)
        np.testing.assert_allclose(a, sk.predict_proba(H), atol=1e-10)


def test_hnb_hist_equals_sklearn_categorical_nb_on_discretised_inputs():
    from sklearn.naive_bayes import CategoricalNB as SKNB
    cols = ["actor_x", "opponents_within_5m", "actor_pitch_zone", "actor_inside_visible_area"]
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.integers(0, K, n)
    H = np.column_stack([rng.integers(0, 16, n), rng.integers(0, 15, n)])
    S = np.column_stack([rng.uniform(0, 105, n), rng.integers(0, 9, n).astype(float), rng.integers(0, 9, n).astype(float),
                         rng.integers(0, 2, n).astype(float)])
    S[rng.random(n) < 0.05, 0] = np.nan
    S[rng.random(n) < 0.05, 1] = np.nan
    m = MC.HybridNB(0.5, cols, "hist", n_bins=10, count_cap=6).fit(H, S, y)
    Z = m.disc.transform(S)
    assert m.disc.types == ["continuous", "count", "categorical", "binary"]
    sk = SKNB(alpha=0.5, min_categories=[16, 15] + m.disc.n_levels).fit(np.column_stack([H, Z]), y)
    np.testing.assert_allclose(m.predict_proba(H, S), sk.predict_proba(np.column_stack([H, Z])), atol=1e-10)


def test_hnb_prior_counted_once_and_log_space_stable():
    H, S, y = _toy(d_cont=0)
    cols = []
    m = MC.HybridNB(1.0, cols).fit(H[:, :0], np.zeros((len(y), 0)), y)
    p = m.predict_proba(H[:, :0], np.zeros((len(y), 0)))
    np.testing.assert_allclose(p[0], np.bincount(y, minlength=K) / len(y), atol=1e-12)   # no inputs -> prior
    z = np.array([[-1e4, -1e4 + 1.0] + [-2e4] * 13])
    q = MC.logsumexp_normalise(z)
    assert np.isfinite(q).all() and abs(q.sum() - 1) < 1e-12 and q[0, 1] > q[0, 0]


def test_hnb_gauss_matches_manual_density():
    rng = np.random.default_rng(3)
    n = 600
    y = rng.integers(0, K, n)
    S = (rng.normal(size=n) + y)[:, None]
    m = MC.HybridNB(1.0, ["actor_distance_to_goal"], "gauss").fit(np.zeros((n, 0), np.int64), S, y)
    mu, var, lpm, lpo = m.gauss[0]
    x = 3.3
    z = m.joint_log(np.zeros((1, 0), np.int64), np.array([[x]]))[0]
    manual = m.log_prior + lpo - 0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)
    np.testing.assert_allclose(z, manual, atol=1e-12)
    zm = m.joint_log(np.zeros((1, 0), np.int64), np.array([[np.nan]]))[0]   # missing -> Bernoulli factor
    np.testing.assert_allclose(zm, m.log_prior + lpm, atol=1e-12)


def test_discretiser_uses_fit_partition_cut_points_only():
    d = MC.SpatialDiscretiser(["actor_x"], n_bins=4)
    d.fit(np.array([[0.0], [1.0], [2.0], [3.0], [4.0]]))
    e = d.edges[0].copy()
    d.transform(np.array([[100.0], [np.nan]]))
    np.testing.assert_array_equal(d.edges[0], e)
    assert d.transform(np.array([[np.nan]]))[0, 0] == d.n_levels[0] - 1


def test_temperature_fit_recovers_known_temperature():
    sys.path.insert(0, str(ROOT / "scripts" / "unified_spatial_experiment9"))
    from scripts.unified_spatial_experiment9.run_worker import fit_temperature
    rng = np.random.default_rng(5)
    z = rng.normal(size=(20000, K)) * 3
    p = MC.logsumexp_normalise(z / 2.5)
    y = np.array([rng.choice(K, p=row) for row in p])
    T, _ = fit_temperature(z, y)
    assert abs(T - 2.5) < 0.1


# ====================================================================== spatial Markov
def test_spatial_markov_with_constant_state_equals_markov_backoff():
    rng = np.random.default_rng(2)
    n = 20000
    H = np.column_stack([rng.integers(0, 16, n), rng.integers(0, 16, n), rng.integers(0, 15, n)])
    y = (H[:, 2] + rng.integers(0, 3, n)) % K
    q = np.zeros(n, np.int64)
    for alpha in (0.1, 1.0):
        a = MC.SpatialMarkov(alpha, 20, 1).fit(H, q, y).predict_proba(H, q)
        b = MarkovBackoff(alpha, 20, True).fit(H, y).predict_proba(H)
        np.testing.assert_allclose(a, b, atol=1e-14)


def test_spatial_markov_hand_example_and_normalisation():
    H = np.array([[3]] * 30 + [[4]] * 5)
    q = np.array([0] * 20 + [1] * 10 + [0] * 5)
    y = np.array([1] * 15 + [2] * 5 + [2] * 10 + [0] * 5)
    m = MC.SpatialMarkov(1.0, 20, 2).fit(H, q, y)
    p = m.predict_proba(np.array([[3], [3], [4]]), np.array([0, 1, 0]))
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p[0, 1], (15 + 1) / (20 + K))             # (e_t = 3, q = 0): 20 rows >= m
    t1 = MarkovBackoff(1.0, 20, True).fit(H, y)
    np.testing.assert_allclose(p[1], t1.predict_proba(np.array([[3]]))[0])  # (3, q = 1): 10 rows < m -> back-off
    np.testing.assert_allclose(p[2], t1.predict_proba(np.array([[4]]))[0])


def test_spatial_markov_spatial_only_is_conditional_frequency():
    q = np.array([0] * 30 + [1] * 25)
    y = np.array([1] * 30 + [2] * 25)
    m = MC.SpatialMarkov(0.5, 20, 2).fit(np.zeros((55, 0), np.int64), q, y)
    p = m.predict_proba(np.zeros((2, 0), np.int64), np.array([0, 1]))
    np.testing.assert_allclose(p[0, 1], 30.5 / (30 + 0.5 * K))
    np.testing.assert_allclose(p[1, 2], 25.5 / (25 + 0.5 * K))


def test_discrete_states_fixed_cut_points():
    import pandas as pd
    f = pd.DataFrame({"actor_pitch_zone": [0, 8, 4], "opponents_within_5m": [0, 5, np.nan]})
    np.testing.assert_array_equal(MC.discrete_state("S-DISC-PRESS", f), [0, 2, 3])
    np.testing.assert_array_equal(MC.discrete_state("S-DISC-ZP", f), [0, 34, 19])


# ====================================================================== windowed HMM
class _HMM:
    def __init__(self, S=3, V=15, Z=0, seed=0):
        rng = np.random.default_rng(seed)
        self.transmat = rng.dirichlet(np.ones(S), size=S)
        self.startprob = rng.dirichlet(np.ones(S))
        self.event_emission = rng.dirichlet(np.ones(V), size=S)
        self.emission = "factorized" if Z else "event"
        self.zone_emission = rng.dirichlet(np.ones(Z), size=S) if Z else None


def _brute(m, events, init, zone_t=None):
    S = len(init)
    num = np.zeros(15)
    for path in itertools.product(range(S), repeat=len(events) + 1):
        pr = init[path[0]]
        for j in range(1, len(path)):
            pr *= m.transmat[path[j - 1], path[j]]
        for j, e in enumerate(events):
            pr *= m.event_emission[path[j], e]
        if zone_t is not None:
            pr *= m.zone_emission[path[len(events) - 1], zone_t]
        num += pr * m.event_emission[path[-1]]
    return num / num.sum()


def test_windowed_hmm_equals_brute_force_enumeration():
    m = _HMM(S=3, Z=9, seed=1)
    st = MC.stationary(m.transmat)
    np.testing.assert_allclose(st @ m.transmat, st, atol=1e-12)
    H = np.array([[2, 5, 7], [15, 4, 1], [15, 15, 9]])
    seq_pos = np.array([10, 1, 0])
    p = MC.hmm_window_predict(m, H, seq_pos)
    np.testing.assert_allclose(p[0], _brute(m, [2, 5, 7], st), atol=1e-12)                 # window inside sequence
    np.testing.assert_allclose(p[1], _brute(m, [4, 1], m.startprob), atol=1e-12)           # reaches the start
    np.testing.assert_allclose(p[2], _brute(m, [9], m.startprob), atol=1e-12)
    pz = MC.hmm_window_predict(m, H[:1], seq_pos[:1], np.array([6]))
    np.testing.assert_allclose(pz[0], _brute(m, [2, 5, 7], st, zone_t=6), atol=1e-12)
    pmiss = MC.hmm_window_predict(m, H[:1], seq_pos[:1], np.array([-1]))                   # missing zone: marginalised
    np.testing.assert_allclose(pmiss[0], p[0], atol=1e-12)


def test_windowed_hmm_full_window_at_start_uses_start_distribution():
    m = _HMM(S=2, seed=4)
    H = np.array([[1, 2]])
    np.testing.assert_allclose(MC.hmm_window_predict(m, H, np.array([1]))[0], _brute(m, [1, 2], m.startprob), atol=1e-12)
    with pytest.raises(ValueError):
        MC.hmm_window_predict(m, H, np.array([0]))      # inconsistent: 2 observed events at position 0


# ====================================================================== random forest
def test_oob_accumulation_equals_sklearn_oob_decision_function():
    from sklearn.ensemble import RandomForestClassifier
    from src.unified_spatial_experiment9 import models_rf as RFm
    rng = np.random.default_rng(0)
    n = 1500
    y = np.arange(n) % K
    X = rng.normal(size=(n, 4)).astype(np.float32) + y[:, None] * 0.2
    res = RFm.fit_predict_forest(X, y, X[:10], {"n_estimators": 30, "max_depth": None, "min_samples_leaf": 3,
                                                 "max_features": "sqrt"}, [123], n_jobs=1)
    ref = RandomForestClassifier(30, min_samples_leaf=3, max_features="sqrt", oob_score=True, random_state=123).fit(X, y)
    ok = res["has_oob"]
    np.testing.assert_allclose(res["p_oob"][ok], ref.oob_decision_function_[ok], atol=1e-12)
    np.testing.assert_allclose(res["p_val"], ref.predict_proba(X[:10]), atol=1e-12)


def test_rf_mixture_and_lambda_selection():
    from src.unified_spatial_experiment9 import models_rf as RFm
    y = np.array([0, 1, 1, 2])
    p = np.zeros((4, K))
    p[0, 0] = 1
    p[1, 1] = 1
    p[2, 0] = 1                    # true class 1 has probability 0
    p[3, 2] = 1
    pi = RFm.class_prior(np.array([0, 1, 1, 2] * 10))
    assert abs(pi.sum() - 1) < 1e-12 and (pi > 0).all()
    q = RFm.mix(p, pi, 0.1)
    np.testing.assert_allclose(q.sum(1), 1)
    assert (q > 0).all()
    lam, sc = RFm.select_lambda(p, y, pi, [1e-6, 1e-3, 0.1])
    assert np.isinf(sc["unsmoothed"]) and lam in (1e-6, 1e-3, 0.1) and np.isfinite(sc[lam])


# ====================================================================== neural models
torch = pytest.importorskip("torch")


def test_mlp_first_layer_equals_linear_on_concatenated_onehot_and_spatial():
    from src.unified_spatial_experiment9 import models_neural as NN
    from src.sequence_models.event_history import encode
    torch.manual_seed(0)
    m = NN.MLPFusion(2, 3, [8, 4], 0.0)
    rng = np.random.default_rng(0)
    H = np.column_stack([rng.integers(0, 16, 20), rng.integers(0, 15, 20)])
    z = torch.from_numpy(rng.normal(size=(20, 3)).astype(np.float32))
    a = m.bias1 + m.emb(torch.from_numpy(NN.onehot_columns(H))).sum(1) + m.lin_s(z)
    x, _ = encode(H)
    W = torch.cat([m.emb.weight.T, m.lin_s.weight], dim=1)
    b = torch.from_numpy(np.hstack([x, z.numpy()]).astype(np.float32)) @ W.T + m.bias1
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    out = m(torch.from_numpy(NN.onehot_columns(H)), z)
    assert out.shape == (20, K)


def test_logits_loss_is_cross_entropy_without_double_softmax():
    import torch.nn.functional as F
    z = torch.randn(7, K, dtype=torch.float64)
    y = torch.randint(0, K, (7,))
    manual = -(z - z.logsumexp(dim=1, keepdim=True))[torch.arange(7), y].mean()
    torch.testing.assert_close(F.cross_entropy(z, y), manual)
    from src.unified_spatial_experiment9.models_neural import softmax64
    p = softmax64(z.numpy())
    np.testing.assert_allclose(p.sum(1), 1)


def test_lstm_fusion_shapes_gradients_and_no_cross_row_leakage():
    from src.unified_spatial_experiment9 import models_neural as NN
    torch.manual_seed(1)
    m = NN.LSTMFusion(5, 6, 16, 2, 8, 0.0)
    ids = torch.randint(0, 15, (12, 5))
    ids[0, :3] = 15                                          # <START> padding before the sequence start
    z = torch.randn(12, 6)
    out = m(ids, z)
    assert out.shape == (12, K)
    out[:, 3].sum().backward()
    assert m.lstm.weight_ih_l0.grad.abs().sum() > 0           # gradient reaches the sequence branch
    assert m.head[0].weight.grad[:, 16:].abs().sum() > 0      # and the spatial input columns
    m.eval()
    with torch.no_grad():
        base = m(ids, z)[0].clone()
        ids2, z2 = ids.clone(), z.clone()
        ids2[1:] = torch.randint(0, 15, (11, 5))              # mutate every OTHER row (later rows, other matches)
        z2[1:] = torch.randn(11, 6)
        torch.testing.assert_close(m(ids2, z2)[0], base)      # stateless: no information crosses rows


def test_fusion_head_has_no_sequence_branch_and_mlp_spatial_only():
    from src.unified_spatial_experiment9 import models_neural as NN
    h = NN.LSTMFusion(0, 6, 16, 2, 8, 0.1)
    assert h.lstm is None and h(torch.zeros(3, 0, dtype=torch.long), torch.randn(3, 6)).shape == (3, K)
    mlp = NN.MLPFusion(0, 6, [8], 0.0)
    assert mlp.emb is None and mlp(torch.zeros(3, 0, dtype=torch.long), torch.randn(3, 6)).shape == (3, K)
    with pytest.raises(ValueError):
        NN.onehot_columns(np.array([[3, 15]]))                  # e_t can never be <START>


def test_neural_training_is_reproducible_and_restores_best_epoch(tmp_path):
    from src.unified_spatial_experiment9 import models_neural as NN
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(0)
    n = 600
    H = np.column_stack([rng.integers(0, 16, n), rng.integers(0, 15, n)])
    y = torch.from_numpy((H[:, 1] % K).astype(np.int64))
    a = NN.model_inputs("MLP", H)
    z = torch.from_numpy(rng.normal(size=(n, 2)).astype(np.float32))
    cand = {"hidden": [8], "dropout": 0.0, "weight_decay": 1e-4, "lr": 1e-2}
    tcfg = {"betas": [0.9, 0.999], "eps": 1e-8, "batch_size": 64, "max_epochs": 4, "patience": 2, "min_delta": 0.0}
    r1 = NN.train("MLP", 2, 2, cand, tcfg, 7, a[:500], z[:500], y[:500], a[500:], z[500:], y[500:])
    r2 = NN.train("MLP", 2, 2, cand, tcfg, 7, a[:500], z[:500], y[:500], a[500:], z[500:], y[500:],
                  resume_path=tmp_path / "r.pt")
    np.testing.assert_allclose(NN.predict_proba(r1["model"], a[500:], z[500:]), NN.predict_proba(r2["model"], a[500:], z[500:]))
    best = min(h["stop_log_loss"] for h in r1["history"])
    assert abs(NN.mean_nll(r1["model"], a[500:], z[500:], y[500:]) - best) < 1e-9


# ====================================================================== checkpoints and leakage guards
def test_checkpoint_atomic_write_and_corruption_detection(tmp_path):
    from src.unified_spatial_experiment9 import common as C
    d = tmp_path / "fold0"
    p = np.full((4, K), 1 / K)
    C.write_ckpt(d, p, np.arange(4), {"x": 1})
    assert C.is_complete(d, 4) and not C.is_complete(d, 5)
    q = np.load(d / "proba.npy")
    q[0, 0] += 1e-3
    q[0, 1] -= 1e-3
    np.save(d / "proba.npy", q)                                # same normalisation, different content
    assert not C.is_complete(d, 4)                             # hash mismatch detected


def test_stopping_matches_reproduce_6b_rule_and_are_training_only():
    from src.unified_spatial_experiment9 import common as C
    from src.sequence_models.mlp_h5_experiment import derive_seed, stopping_split
    train = list(range(1000, 1244))
    fit, stop = C.stopping_matches(train, 3, 0.10)
    ref = stopping_split(train, 0.10, derive_seed(20261123, 7, 3, 0))
    assert (fit, stop) == ref and set(stop) <= set(train) and not set(fit) & set(stop)


def test_worker_isolation_guard():
    from scripts.unified_spatial_experiment9 import run_worker as W
    if "xgboost" in sys.modules:
        with pytest.raises(RuntimeError):
            W.assert_isolation("MLP")
    if "torch" in sys.modules:
        with pytest.raises(RuntimeError):
            W.assert_isolation("RF")


# ------------------------------------------------------------------------------------------ demo CLI
def test_demo_refuses_final_test_before_reading_data(monkeypatch):
    import importlib.util
    import json as _json
    p = ROOT / "scripts/unified_spatial_experiment9/demo_predict.py"
    spec = importlib.util.spec_from_file_location("exp9_demo", p)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    ft = sorted(_json.loads(demo.SPLIT_MANIFEST.read_text())["final_test_match_ids"])[0]
    import pandas as pd

    def boom(*a, **k):
        raise AssertionError("data was read for a final-test match")
    monkeypatch.setattr(pd, "read_parquet", boom)
    with pytest.raises(SystemExit) as e:
        demo.main(["--match-id", str(ft)])
    assert "REFUSED" in str(e.value)


# ------------------------------------------------------------------------------------------ performance amendments
def test_fold_claim_is_exclusive_and_stale_locks_are_taken_over(tmp_path):
    import json as _json
    import subprocess
    from src.unified_spatial_experiment9 import common as C
    a = C.claim("primary|LSTM|H5|fold0", tmp_path)
    assert a is not None and a.exists()
    assert C.claim("primary|LSTM|H5|fold0", tmp_path) == a            # same process: idempotent
    # a live foreign owner blocks the claim
    p = subprocess.Popen(["sleep", "30"])
    try:
        a.write_text(_json.dumps({"pid": p.pid}))
        assert C.claim("primary|LSTM|H5|fold0", tmp_path) is None
    finally:
        p.kill()
        p.wait()
    # the owner is dead -> stale lock is taken over
    b = C.claim("primary|LSTM|H5|fold0", tmp_path)
    assert b is not None and _json.loads(b.read_text())["pid"] == __import__("os").getpid()
    C.release(b)
    assert not b.exists()


def test_rf_probabilities_do_not_depend_on_n_jobs():
    from sklearn.datasets import make_classification
    from src.unified_spatial_experiment9 import models_rf as RFm
    X, y = make_classification(3000, 12, n_informative=8, n_classes=15, n_clusters_per_class=1, random_state=1)
    cand = {"n_estimators": 8, "max_depth": None, "min_samples_leaf": 5, "max_features": "sqrt"}
    r1 = RFm.fit_predict_forest(X[:2500].astype(np.float32), y[:2500], X[2500:].astype(np.float32), cand, [1, 2], 1)
    r4 = RFm.fit_predict_forest(X[:2500].astype(np.float32), y[:2500], X[2500:].astype(np.float32), cand, [1, 2], 4,
                                keep_models=True)
    assert np.array_equal(r1["p_val"], r4["p_val"]) and np.array_equal(r1["p_oob"], r4["p_oob"])
    assert np.array_equal(RFm.forest_sum_proba(r4["forests"], X[2500:].astype(np.float32)), r4["p_val"])
