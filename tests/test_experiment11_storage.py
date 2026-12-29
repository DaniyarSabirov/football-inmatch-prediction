"""Regression tests for the float32 storage defect (decision log #23, errata X3)."""
from __future__ import annotations

import numpy as np

from src.experiment11.storage import F32_TINY, safe_proba_array


def _rows(*vals):
    p = np.array(vals, dtype=np.float64)
    return p / p.sum(1, keepdims=True)


def test_float32_kept_when_no_underflow():
    p = _rows([0.7, 0.2, 0.1], [0.5, 0.5, 1e-8])
    q, why = safe_proba_array(p)
    assert q.dtype == np.float32 and "float32" in why
    assert np.allclose(q, p, rtol=2 ** -23, atol=0)


def test_underflow_forces_float64():
    # the Gaussian-NB case: a positive probability below the float32 range must not become 0
    p = np.array([[1 - 1e-300, 1e-300, 0.0]])
    q, why = safe_proba_array(p)
    assert q.dtype == np.float64 and q[0, 1] == 1e-300 and "float64" in why
    assert np.float32(1e-300) == 0                      # the original defect


def test_subnormal_range_forces_float64():
    p = np.array([[1.0 - 1e-40, 1e-40]])
    q, _ = safe_proba_array(p)
    assert q.dtype == np.float64                         # 1e-40 < float32 tiny: subnormal precision loss
    assert 1e-40 < F32_TINY


def test_exact_zeros_are_preserved_in_float32():
    p = np.array([[0.5, 0.5, 0.0]])                      # unsmoothed RF: genuine zeros
    q, _ = safe_proba_array(p)
    assert q.dtype == np.float32 and q[0, 2] == 0


def test_float64_request():
    q, why = safe_proba_array(np.array([[1.0]]), prefer="float64")
    assert q.dtype == np.float64 and why == "float64 requested"
