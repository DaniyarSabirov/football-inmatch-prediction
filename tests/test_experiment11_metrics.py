"""Experiment 11: reference tests of the independent metric implementation (src/experiment11/metrics.py).

Each metric is compared with (a) a hand calculation on a tiny example and (b) scikit-learn where it has an
equivalent. The tests also pin the conventions that matter for interpretation (strict vs clipped log loss,
Brier decompositions, never-predicted classes in macro-F1).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, log_loss,
                             accuracy_score)

from src.experiment11 import metrics as MX

K = 15


def _toy(seed=0, n=400):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, K)) * 2
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    y = rng.integers(0, K, size=n)
    return P, y


def test_log_loss_hand_example():
    P = np.full((3, K), 0.0)
    P[0, 0], P[0, 1] = 0.5, 0.5
    P[1, 2] = 1.0
    P[2, 3], P[2, 4] = 0.25, 0.75
    y = np.array([0, 2, 3])
    r = MX.log_loss(P, y)
    assert r["strict_nll"] == pytest.approx((math.log(2) + 0 + math.log(4)) / 3)
    assert r["n_true_class_zero"] == 0
    y2 = np.array([0, 2, 5])                                    # true class with probability exactly 0
    r2 = MX.log_loss(P, y2)
    assert math.isinf(r2["strict_nll"]) and r2["n_true_class_zero"] == 1
    assert r2["clipped_nll"] == pytest.approx((math.log(2) + 0 - math.log(1e-15)) / 3)


def test_log_loss_matches_sklearn():
    P, y = _toy()
    assert MX.log_loss(P, y)["strict_nll"] == pytest.approx(log_loss(y, P, labels=np.arange(K)), rel=1e-12)


def test_brier_decompositions():
    P, y = _toy(1)
    b = MX.brier(P, y)
    onehot = np.eye(K)[y]
    ref = ((P - onehot) ** 2).sum(1).mean()
    assert b["brier"] == pytest.approx(ref)
    assert b["brier_output_component"].sum() == pytest.approx(ref)          # output-column components add up
    w = np.bincount(y, minlength=K) / len(y)
    assert np.nansum(w * b["brier_given_true"]) == pytest.approx(ref)      # target-conditional: support-weighted


def test_prf_and_never_predicted_class():
    y = np.array([0, 0, 1, 1, 2, 2])
    yhat = np.array([0, 0, 1, 0, 0, 1])                          # class 2 never predicted, classes 3..14 absent
    d = MX.prf(MX.confusion(y, yhat, K))
    assert np.isnan(d["precision"][2]) and d["f1"][2] == 0.0
    assert d["accuracy"] == pytest.approx(accuracy_score(y, yhat))
    # macro over all K classes (absent classes count as F1 = 0), as stated in the module convention
    assert d["macro_f1"] == pytest.approx(f1_score(y, yhat, labels=np.arange(K), average="macro", zero_division=0))
    assert d["weighted_f1"] == pytest.approx(f1_score(y, yhat, labels=np.arange(K), average="weighted", zero_division=0))
    assert d["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, yhat))


def test_average_precision_matches_sklearn_with_ties():
    P, y = _toy(2, 1000)
    P = np.round(P, 2)                                           # many ties
    for c in range(K):
        if (y == c).any():
            assert MX.average_precision(P[:, c], y == c) == pytest.approx(average_precision_score(y == c, P[:, c]), abs=1e-12)


def test_ece_perfectly_calibrated_bins_is_zero_and_simple_case():
    # 10 rows with confidence 0.8 of which 8 correct -> ECE 0; all-wrong at confidence 1 -> ECE 1
    P = np.zeros((10, K))
    P[:, 0], P[:, 1] = 0.8, 0.2
    y = np.array([0] * 8 + [1] * 2)
    assert MX.ece_top_label(P, y) == pytest.approx(0.0, abs=1e-12)
    P2 = np.zeros((4, K))
    P2[:, 0] = 1.0
    assert MX.ece_top_label(P2, np.ones(4, dtype=int)) == pytest.approx(1.0)


def test_confidence_profile_rank_and_topk():
    P = np.zeros((2, K))
    P[0, :3] = [0.5, 0.3, 0.2]
    P[1, :3] = [0.6, 0.1, 0.3]
    y = np.array([1, 1])
    prof, arr = MX.confidence_profile(P, y)
    assert list(arr["rank"]) == [2, 3]
    assert prof["top1"] == 0 and prof["top2"] == 0.5 and prof["top3"] == 1.0
    assert prof["share_incorrect_true_is_rank2"] == 0.5
