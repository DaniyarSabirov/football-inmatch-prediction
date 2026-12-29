"""Tests of the follow-up analysis helpers (weighted ranking metrics, prior-power switch direction)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.experiment11.followup_analysis import Ranker, ap_reps_fast, cm_metrics
from src.experiment11 import bootstrap as BS
from src.experiment11 import metrics as MX


def test_weighted_ap_and_auc_equal_physical_duplication_with_ties():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 8, 600)
    s = np.round(rng.random(600), 2)                               # many ties
    pos = rng.random(600) < 0.1 + 0.3 * s
    r = Ranker(s, pos, g)
    for w in [np.ones(8), *BS.draws(8, B=20).astype(float)]:
        idx = np.repeat(np.arange(600), w[g].astype(int))
        ap, auc = r(w)
        assert ap == pytest.approx(average_precision_score(pos[idx], s[idx]), abs=1e-12)
        for chunk in (3, 4000):
            assert ap_reps_fast(s, pos, g, w[None], chunk)[0] == pytest.approx(ap, abs=1e-12)
        assert auc == pytest.approx(roc_auc_score(pos[idx], s[idx]), abs=1e-12)


def test_cm_metrics_agree_with_reference():
    rng = np.random.default_rng(1)
    y, yh = rng.integers(0, 15, 3000), rng.integers(0, 13, 3000)
    cm = MX.confusion(y, yh, 15)
    a, b = cm_metrics(cm.astype(float)), MX.prf(cm)
    for k in ("accuracy", "macro_f1", "balanced_accuracy", "weighted_f1"):
        assert a[k] == pytest.approx(b[k], abs=1e-14)


def test_prior_power_only_switches_to_a_rarer_class():
    # gamma > 0: b beats the argmax a only if gamma (log pi_a - log pi_b) > log p_a - log p_b >= 0, so pi_b < pi_a
    rng = np.random.default_rng(2)
    pi = rng.dirichlet(np.ones(15) * 0.5)
    P = rng.dirichlet(pi * 5 + 0.05, 5000)
    P = np.maximum(P, 1e-12)
    a, b = P.argmax(1), (np.log(P) - 0.45 * np.log(pi)).argmax(1)
    assert (a != b).any() and (pi[b] < pi[a])[a != b].all()
