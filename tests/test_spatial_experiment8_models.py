"""Experiment 8: runtime isolation (crash of 2026-12-08), MLR solver correctness, training-only
preprocessing, probability validity and causality of the spatial features."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.spatial_experiment8 import models as M
from src.spatial_experiment8.registry import ALL_GROUPS, FEATURE_NAMES, columns_of

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(8)


# ----------------------------------------------------------------------------- runtime isolation
def test_experiment_modules_never_import_torch_or_eager_xgboost():
    code = ("import sys; sys.path.insert(0, '.');"
            "import src.spatial_experiment8.models, src.spatial_experiment8.extraction, src.spatial_experiment8.registry,"
            " src.spatial_experiment8.geometry;"
            "from src.spatial_experiment8.models import loaded_openmp_runtimes;"
            "import json; print(json.dumps({'torch': 'torch' in sys.modules, 'xgboost': 'xgboost' in sys.modules,"
            " 'omp': loaded_openmp_runtimes()}))")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert info["torch"] is False and info["xgboost"] is False
    assert not any("torch" in p for p in info["omp"])


def test_no_torch_import_in_experiment8_sources():
    for p in list((ROOT / "src/spatial_experiment8").glob("*.py")) + list((ROOT / "scripts/spatial_experiment8").glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert "import torch" not in text and "from torch" not in text, p


def test_runtime_guard_refuses_torch_and_xgboost_in_mlr_worker(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", object())
    with pytest.raises(RuntimeError, match="torch"):
        M.assert_runtime_isolation("XGB")
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.setitem(sys.modules, "xgboost", sys.modules.get("xgboost", object()))
    with pytest.raises(RuntimeError, match="MLR worker"):
        M.assert_runtime_isolation("MLR")


# ----------------------------------------------------------------------------- MLR solver
def _problem(n=4000, p=7, seed=3):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, p))
    Wt = r.standard_normal((p, M.K)) * 0.7
    Z = X @ Wt + r.standard_normal(M.K)
    y = np.array([r.choice(M.K, p=row) for row in M.softmax64(Z)])
    for k in range(M.K):          # every class present
        y[k] = k
    return X, y


def test_objective_gradient_matches_finite_differences():
    X, y = _problem(300, 4)
    th = RNG.standard_normal(4 * M.K + M.K) * 0.1
    f, g = M.mlr_objective_and_gradient64(th, X, y, 0.5)
    for j in RNG.choice(len(th), 12, replace=False):
        e = np.zeros_like(th)
        e[j] = 1e-6
        fd = (M.mlr_objective_and_gradient64(th + e, X, y, 0.5)[0] - M.mlr_objective_and_gradient64(th - e, X, y, 0.5)[0]) / 2e-6
        assert g[j] == pytest.approx(fd, rel=1e-5, abs=1e-8)


def test_lbfgs_mlr_equals_sklearn_multinomial_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    X, y = _problem()
    for C in (0.01, 1.0, 100.0):
        ours = M.LBFGSMLR(C, gtol64=1e-9)
        info = ours.fit(X, y)
        assert info["converged"]
        sk = LogisticRegression(C=C, solver="lbfgs", tol=1e-12, max_iter=20000).fit(X, y)
        np.testing.assert_allclose(ours.predict_proba(X), sk.predict_proba(X), atol=2e-6)
        np.testing.assert_allclose(ours.coef_ - ours.coef_.mean(0), sk.coef_ - sk.coef_.mean(0), atol=1e-4)


def test_lbfgs_mlr_warm_start_reaches_same_optimum():
    X, y = _problem(seed=5)
    a = M.LBFGSMLR(1.0, gtol64=1e-9)
    a.fit(X, y)
    b = M.LBFGSMLR(1.0, gtol64=1e-9)
    b.fit(X, y, init=(RNG.standard_normal(a.coef_.shape), RNG.standard_normal(M.K)))
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), atol=1e-6)


def test_mlr_probabilities_valid_and_softmax_stable():
    P = M.softmax64(np.array([[1000.0, 0.0, -1000.0] + [0.0] * 12, [0.0] * 15]))
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1)
    X, y = _problem(800, 3)
    m = M.LBFGSMLR(1.0)
    m.fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (800, 15) and np.allclose(P.sum(1), 1, atol=1e-12) and (P > 0).all()


def test_lbfgs_mlr_refuses_missing_class():
    X, y = _problem(500, 3)
    y[y == 14] = 0
    with pytest.raises(ValueError, match="absent"):
        M.LBFGSMLR(1.0).fit(X, y)


# ----------------------------------------------------------------------------- preprocessing
def test_preprocessor_uses_training_statistics_only():
    cols = columns_of(["S-ACTOR", "S-LOCAL"])
    S = RNG.normal(size=(1000, len(cols)))
    S[:, cols.index("actor_pitch_third")] = RNG.integers(0, 3, 1000)
    S[:, cols.index("actor_pitch_zone")] = RNG.integers(0, 9, 1000)
    S[RNG.random(1000) < 0.1, cols.index("nearest_opponent_distance")] = np.nan
    tr, va = np.arange(600), np.arange(600, 1000)
    pre = M.SpatialPreprocessor(cols).fit(S[tr])
    j = pre.numeric.index("nearest_opponent_distance")
    assert pre.mean[j] == pytest.approx(np.nanmean(S[tr, cols.index("nearest_opponent_distance")]))
    S2 = S.copy()
    S2[va] += 1000.0                                      # changing validation rows cannot change the fit
    pre2 = M.SpatialPreprocessor(cols).fit(S2[tr])
    np.testing.assert_array_equal(pre.mean, pre2.mean)
    np.testing.assert_array_equal(pre.std, pre2.std)
    Z = pre.transform(S[tr])
    assert np.abs(Z[:, : len(pre.numeric)].mean(0)).max() < 1e-10                # imputed + standardised
    assert "nearest_opponent_distance" in pre.indicator
    assert Z.shape[1] == len(pre.output_names())


def test_preprocessor_rejects_unregistered_category():
    cols = columns_of(["S-ACTOR"])
    S = np.zeros((10, len(cols)))
    S[0, cols.index("actor_pitch_zone")] = 9
    pre = M.SpatialPreprocessor(cols).fit(np.zeros((10, len(cols))))
    with pytest.raises(ValueError):
        pre.transform(S)


def test_registry_groups_partition_the_features():
    union = [c for g in ALL_GROUPS for c in columns_of([g])]
    assert sorted(union) == sorted(FEATURE_NAMES) and len(union) == len(set(union))
    assert columns_of(["S-GEO"]) == [c for c in FEATURE_NAMES if c in set(union) - set(columns_of(["S-VIS"]))]


def test_xgb_design_keeps_nan_and_history_width():
    H = np.array([[15, 15, 15, 15, 0], [3, 4, 5, 6, 7]])
    S = np.array([[np.nan, 1.0], [2.0, 3.0]])
    X = M.xgb_design(H, S)
    assert X.shape == (2, 79 + 2) and np.isnan(X[0, 79]) and X.dtype == np.float32


# ----------------------------------------------------------------------------- causality on real data
def _dev_match():
    try:
        from src.sequence_models.config_v2 import load_config_v2
        from src.sequence_models.experiment_v2 import load_partition
        part = load_partition(load_config_v2())
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"partition unavailable: {exc}")
    m = sorted(part.tier_b)[7]
    from src.spatial_experiment8.extraction import load_raw_match
    if not (ROOT / f"data/raw/statsbomb/data/three-sixty/{m}.json").exists():
        pytest.skip("raw development data not available")
    return (*load_raw_match(m, part.final_test), part)


def _same(a, b):
    for k in FEATURE_NAMES:
        x, y = a[k], b[k]
        assert (isinstance(x, float) and np.isnan(x) and np.isnan(y)) or x == y, k


def test_features_invariant_to_truncating_the_future():
    from src.spatial_experiment8.extraction import extract_match
    events, frames, _ = _dev_match()
    full = extract_match(events, frames).set_index("event_id")
    ids = [e["id"] for e in events if e["id"] in full.index]
    for cut_id in [ids[k] for k in np.linspace(5, len(ids) - 2, 6).astype(int)]:
        pos = next(i for i, e in enumerate(events) if e["id"] == cut_id)
        ev_cut = events[: pos + 1]
        keep = {e["id"] for e in ev_cut}
        fr_cut = {k: v for k, v in frames.items() if k in keep}
        part = extract_match(ev_cut, fr_cut).set_index("event_id")
        for eid in part.index:                              # the cut event and every earlier one
            _same(full.loc[eid], part.loc[eid])


def test_features_invariant_to_perturbing_future_snapshots():
    from src.spatial_experiment8.extraction import extract_match
    events, frames, _ = _dev_match()
    full = extract_match(events, frames).set_index("event_id")
    ids = [e["id"] for e in events if e["id"] in full.index]
    cut = ids[len(ids) // 2]
    pos = next(i for i, e in enumerate(events) if e["id"] == cut)
    later = {e["id"] for e in events[pos + 1:]}
    fr2 = copy.deepcopy(frames)
    for k in later & set(fr2):
        for p in fr2[k].get("freeze_frame") or []:
            p["location"] = [120 - p["location"][0], 80 - p["location"][1]]
            p["teammate"] = not p.get("teammate")
    ev2 = copy.deepcopy(events)
    for e in ev2[pos + 1:]:
        if isinstance(e.get("location"), list):
            e["location"] = [119.0 - e["location"][0] * 0.5, 3.0]
    pert = extract_match(ev2, fr2).set_index("event_id")
    for eid in ids[: ids.index(cut) + 1]:
        _same(full.loc[eid], pert.loc[eid])


def test_lockstep_min_delta_stops_earlier_and_zero_reproduces_strict_rule():
    import xgboost as xgb
    r = np.random.default_rng(0)
    X = r.standard_normal((3000, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int) * 3 + r.integers(0, 3, 3000)
    y[:15] = np.arange(15)
    inner = [(xgb.DMatrix(X[:2000], label=y[:2000], nthread=1), xgb.DMatrix(X[2000:], label=y[2000:], nthread=1), 1000)]
    p = M.xgb_params({"max_bin": 32}, {"max_depth": 2, "learning_rate": 0.3}, 1, 1)
    strict = M.lockstep_curve(p, inner, 300, 10)
    loose = M.lockstep_curve(p, inner, 300, 10, min_delta=1e-2)
    assert len(loose) <= len(strict)
    np.testing.assert_allclose(loose, strict[: len(loose)])          # identical path, earlier stop


def test_mlr_hessian_matches_finite_differences_of_gradient():
    X, y = _problem(300, 4, seed=3)
    rng = np.random.default_rng(9)
    theta = rng.standard_normal(4 * M.K + M.K) * 0.3
    H = M.mlr_hessian64(theta, X, 2.0, chunk=97)          # chunking must not matter
    eps = 1e-6
    for j in rng.choice(len(theta), 12, replace=False):
        e = np.zeros_like(theta)
        e[j] = eps
        fd = (M.mlr_objective_and_gradient64(theta + e, X, y, 2.0)[1]
              - M.mlr_objective_and_gradient64(theta - e, X, y, 2.0)[1]) / (2 * eps)
        np.testing.assert_allclose(H[:, j], fd, atol=1e-7)
    lam = np.linalg.eigvalsh(H)
    assert (lam > -1e-12).all() and (lam < 1e-12 * lam.max()).sum() == 1   # one null direction: intercept shift


def test_newton_polish_equals_sklearn_and_lbfgs():
    from sklearn.linear_model import LogisticRegression
    X, y = _problem()
    for C in (0.01, 1.0, 100.0):
        nt = M.LBFGSMLR(C, gtol64=1e-9, polish="newton", gtol32=1e-3)
        info = nt.fit(X, y)
        assert info["converged"] and info["polish"] == "newton" and info["n_iter_float64"] <= 50
        lb = M.LBFGSMLR(C, gtol64=1e-9)
        lb.fit(X, y)
        sk = LogisticRegression(C=C, solver="lbfgs", tol=1e-12, max_iter=20000).fit(X, y)
        np.testing.assert_allclose(nt.predict_proba(X), sk.predict_proba(X), atol=2e-6)
        np.testing.assert_allclose(nt.predict_proba(X), lb.predict_proba(X), atol=1e-7)


def test_lbfgs_default_polish_unchanged():
    m = M.LBFGSMLR(10.0)
    assert m.polish == "lbfgs" and m.gtol32 == 1e-6 / 4


def test_float32_hessian_newton_reaches_same_optimum():
    X, y = _problem(seed=11)
    a = M.LBFGSMLR(1.0, gtol64=1e-9, polish="newton", gtol32=1e-3)
    b = M.LBFGSMLR(1.0, gtol64=1e-9, polish="newton", gtol32=1e-3, hessian_float32=True)
    assert a.fit(X, y)["converged"] and b.fit(X, y)["converged"]
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), atol=1e-7)
    th = np.zeros(X.shape[1] * M.K + M.K) + 0.1
    np.testing.assert_allclose(M.mlr_hessian64(th, X, 1.0, gemm_dtype=np.float32), M.mlr_hessian64(th, X, 1.0),
                               rtol=0, atol=1e-5)


def test_demo_cli_refuses_final_test_match_before_reading_data():
    root = Path(__file__).resolve().parents[1]
    ft = json.loads((root / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"][0]
    r = subprocess.run([sys.executable, "scripts/spatial_experiment8/demo_predict.py", "--match-id", str(ft)],
                       cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr)
