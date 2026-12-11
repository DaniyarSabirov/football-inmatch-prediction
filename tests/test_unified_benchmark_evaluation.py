"""Level-2 verification of the centralized evaluator (src/unified_benchmark/evaluation.py).

Every metric is compared with (a) a hand calculation, (b) an independent pure-Python loop
implementation written here (no project code), and (c) scikit-learn where it has the metric.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, precision_recall_fscore_support

from src.unified_benchmark import evaluation as ev
from src.unified_benchmark.registry import K, SHOT


# --------------------------------------------------------------------------- reference implementations
def ref_nll(y, p):
    tot = 0.0
    for i, yi in enumerate(y):
        if p[i][yi] == 0:
            return math.inf
        tot += -math.log(p[i][yi])
    return tot / len(y)


def ref_brier(y, p):
    tot = 0.0
    for i, yi in enumerate(y):
        for k in range(len(p[i])):
            tot += (p[i][k] - (1.0 if k == yi else 0.0)) ** 2
    return tot / len(y)


def ref_f1s(y, d, n_classes):
    out = []
    for k in range(n_classes):
        tp = sum(1 for a, b in zip(y, d) if a == k and b == k)
        fp = sum(1 for a, b in zip(y, d) if a != k and b == k)
        fn = sum(1 for a, b in zip(y, d) if a == k and b != k)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return out


def ref_ap(labels, scores):
    """AP = sum_n (R_n - R_{n-1}) P_n over distinct thresholds (ties grouped), by brute force."""
    pos = sum(labels)
    ap, r_prev = 0.0, 0.0
    for t in sorted(set(scores), reverse=True):
        sel = [l for l, s in zip(labels, scores) if s >= t]
        tp = sum(sel)
        r, prec = tp / pos, tp / len(sel)
        ap += (r - r_prev) * prec
        r_prev = r
    return ap


def random_problem(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    y[:K] = np.arange(K)
    p = rng.dirichlet(np.full(K, 0.7), n)
    return y, p


# --------------------------------------------------------------------------- hand-calculated examples
def test_hand_example_three_rows():
    # 3 rows, true classes Pass(0), Shot(5), Carry(1)
    p = np.full((3, K), 0.0)
    p[0, [0, 1]] = [0.7, 0.3]            # p(Pass)=0.7, true Pass
    p[1, [0, 5]] = [0.9, 0.1]            # p(Shot)=0.1, true Shot
    p[2, [0, 1]] = [0.5, 0.5]            # tie Pass/Carry -> argmax Pass (smallest id); true Carry
    y = np.array([0, 5, 1])
    m, pc = ev.evaluate(y, p)
    nll = -(math.log(0.7) + math.log(0.1) + math.log(0.5)) / 3      # = 1.1215...
    assert m["strict_nll"] == pytest.approx(nll, abs=1e-15)
    assert m["strict_total_loglik"] == pytest.approx(-3 * nll, abs=1e-14)
    brier = ((0.3 ** 2 + 0.3 ** 2) + (0.9 ** 2 + 0.9 ** 2) + (0.5 ** 2 + 0.5 ** 2)) / 3   # 0.18 + 1.62 + 0.5
    assert m["brier"] == pytest.approx(brier, abs=1e-15) and m["brier"] == pytest.approx(0.7666666666666667)
    assert m["accuracy"] == pytest.approx(1 / 3)                     # only row 0 correct (tie -> Pass)
    # Pass: TP 1, FP 2 -> P 1/3, R 1 -> F1 0.5; Carry, Shot: F1 0; others 0
    assert pc.at[0, "f1"] == pytest.approx(0.5) and m["macro_f1"] == pytest.approx(0.5 / 15)
    assert m["weighted_f1"] == pytest.approx(0.5 * 1 / 3)
    # Shot AP: one positive with the highest Shot score (0.1 vs 0, 0) -> AP 1
    assert m["shot_ap"] == pytest.approx(1.0)


def test_perfect_and_uniform_predictions():
    y = np.arange(K).repeat(3)
    perfect = np.eye(K)[y]
    m, _ = ev.evaluate(y, perfect)
    assert m["strict_nll"] == 0.0 and m["brier"] == 0.0 and m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    uni = np.full((len(y), K), 1 / K)
    m, _ = ev.evaluate(y, uni)
    assert m["strict_nll"] == pytest.approx(math.log(15))            # 2.70805...
    assert m["brier"] == pytest.approx(1 - 1 / K)                     # (14/15)^2 + 14 (1/15)^2 = 14/15
    assert m["brier_scaled_by_K"] == pytest.approx((1 - 1 / K) / K)
    assert m["accuracy"] == pytest.approx(1 / K)                      # all ties -> class 0


def test_zero_true_class_probability_gives_infinite_strict_and_finite_clipped():
    y = np.array([0, 1])
    p = np.zeros((2, K))
    p[0, 0] = 1.0
    p[1, 0] = 1.0                       # true class 1 gets 0
    m, _ = ev.evaluate(y, p)
    assert m["strict_nll"] == math.inf and m["n_true_class_zero"] == 1
    eps = ev.EPS64
    assert m["clipped_nll"] == pytest.approx((-math.log(1 - eps) - math.log(eps)) / 2)
    assert m["clipped_nll"] == pytest.approx(log_loss(y, p, labels=range(K)))   # sklearn 1.9 clips at eps


def test_extremely_small_probabilities_are_not_altered():
    y = np.array([3])
    p = np.full((1, K), (1 - 1e-300) / (K - 1))
    p[0, 3] = 1e-300
    assert ev.evaluate(y, p)[0]["strict_nll"] == pytest.approx(300 * math.log(10))


def test_clip_renormalize_is_a_distribution_with_floor():
    p = np.zeros((1, K))
    p[0, 0] = 1.0
    q = ev.clip_renormalize(p, 1e-6)
    assert q.sum() == pytest.approx(1.0) and q.min() == pytest.approx(1e-6 / (1 + (K - 1) * 1e-6))


def test_invalid_distributions_are_rejected():
    y, p = random_problem(20)
    with pytest.raises(ev.InvalidProbabilities):
        ev.evaluate(y, p * 1.01)
    bad = p.copy()
    bad[0, 0] = -1e-3
    bad[0, 1] += 1e-3
    with pytest.raises(ev.InvalidProbabilities):
        ev.evaluate(y, bad)
    with pytest.raises(ev.InvalidProbabilities):
        ev.evaluate(y, p[:, :14] / p[:, :14].sum(1, keepdims=True))
    nan = p.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ev.InvalidProbabilities):
        ev.evaluate(y, nan)


def test_incorrect_column_order_changes_every_probability_metric():
    y, p = random_problem()
    perm = np.roll(np.arange(K), 1)
    m1, _ = ev.evaluate(y, p)
    m2, _ = ev.evaluate(y, p[:, perm])
    assert m1["strict_nll"] != m2["strict_nll"] and m1["shot_ap"] != m2["shot_ap"]


# --------------------------------------------------------------------------- against references / sklearn
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_metrics_equal_independent_references(seed):
    y, p = random_problem(seed=seed)
    m, pc = ev.evaluate(y, p)
    yl, pl = y.tolist(), p.tolist()
    d = [max(range(K), key=lambda k: (pl[i][k], -k)) for i in range(len(yl))]
    assert m["strict_nll"] == pytest.approx(ref_nll(yl, pl), rel=1e-13)
    assert m["strict_nll"] == pytest.approx(log_loss(y, p, labels=range(K)), rel=1e-13)
    assert m["brier"] == pytest.approx(ref_brier(yl, pl), rel=1e-13)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, d))
    f1 = ref_f1s(yl, d, K)
    assert np.allclose(pc["f1"], f1, atol=1e-15)
    assert m["macro_f1"] == pytest.approx(f1_score(y, d, labels=range(K), average="macro", zero_division=0))
    assert m["weighted_f1"] == pytest.approx(f1_score(y, d, labels=range(K), average="weighted", zero_division=0))
    pr, rc, _, _ = precision_recall_fscore_support(y, d, labels=range(K), zero_division=0)
    assert np.allclose(pc["precision"], pr) and np.allclose(pc["recall"], rc)
    labels = [int(v == SHOT) for v in yl]
    assert m["shot_ap"] == pytest.approx(ref_ap(labels, [r[SHOT] for r in pl]), rel=1e-12)


def test_average_precision_with_ties_is_stepwise_not_trapezoid():
    labels = [1, 0, 1, 0, 0, 1]
    scores = [0.9, 0.9, 0.5, 0.5, 0.2, 0.1]
    # thresholds 0.9: P=1/2,R=1/3; 0.5: P=2/4,R=2/3; 0.2: P=2/5; 0.1: P=3/6,R=1
    expected = (1 / 3) * 0.5 + (1 / 3) * 0.5 + (1 / 3) * 0.5
    assert ref_ap(labels, scores) == pytest.approx(expected)
    assert average_precision_score(labels, scores) == pytest.approx(expected)


def test_absent_class_counts_as_zero_f1_in_fixed_universe():
    y = np.array([0, 0, 1, 1])
    p = np.zeros((4, K))
    p[[0, 1], 0] = 1.0
    p[[2, 3], 1] = 1.0
    m, pc = ev.evaluate(y, p)
    assert m["macro_f1"] == pytest.approx(2 / 15)         # 13 absent classes contribute 0 each
    assert np.isnan(pc.at[SHOT, "average_precision"])     # AP undefined without positives


def test_binary_log_loss_equals_logistic_loss():
    # binary cross-entropy with p = sigmoid(z) equals log(1 + exp(-z)) for y=1 and log(1+exp(z)) for y=0
    z = np.array([-2.0, 0.3, 4.0])
    yb = np.array([1, 0, 1])
    pb = 1 / (1 + np.exp(-z))
    bce = -(yb * np.log(pb) + (1 - yb) * np.log(1 - pb))
    logistic = np.log1p(np.exp(-np.where(yb == 1, z, -z)))
    assert np.allclose(bce, logistic)


# --------------------------------------------------------------------------- bootstrap
def test_bootstrap_matches_direct_recomputation_and_handles_infinity():
    rng = np.random.default_rng(3)
    y, p = random_problem(300, 4)
    groups = rng.integers(0, 12, len(y))
    p = p.copy()
    p[0] = 0.0
    p[0, (y[0] + 1) % K] = 1.0           # one zero true-class row in match groups[0]
    s = ev.per_match(y, p, groups)
    mult = ev.multiplicities(len(s["matches"]), 50, 7)
    r = ev.replicate_metrics(s, mult)
    for b in range(10):
        idx = np.concatenate([np.flatnonzero(groups == m).repeat(1) for m, c in zip(s["matches"], mult[b]) for _ in range(int(c))])
        direct = ev.nll_rows(y[idx], p[idx]).mean() if len(idx) else np.nan
        if np.isinf(direct):
            assert np.isinf(r["strict_nll"][b])
        else:
            assert r["strict_nll"][b] == pytest.approx(direct, rel=1e-12)
        assert r["brier"][b] == pytest.approx(ev.brier_rows(y[idx], p[idx]).mean(), rel=1e-12)
    zero_match = np.searchsorted(s["matches"], groups[0])
    assert np.array_equal(np.isinf(r["strict_nll"]), mult[:, zero_match] > 0)


def test_percentile_interval_with_infinite_replicates():
    r = np.r_[np.linspace(0, 1, 90), np.full(10, np.inf)]
    lo, hi = ev.percentile_interval(r)
    assert np.isfinite(lo) and hi == math.inf
    lo, hi = ev.percentile_interval(np.linspace(0, 1, 101))
    assert lo == pytest.approx(0.025) and hi == pytest.approx(0.975)
