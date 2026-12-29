"""Regression tests for the corrected percentile interval (docs/errata_2026-12-28.md, E1).

The original implementation is reproduced here verbatim, so the tests prove that the correction changes the result
ONLY when a -inf replicate determines an endpoint.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.unified_benchmark import evaluation as ev


def _original(r, level=0.95):
    r = np.sort(np.asarray(r, dtype=np.float64))
    a = (1 - level) / 2
    out = []
    for q in (a, 1 - a):
        h = (len(r) - 1) * q
        lo, hi = int(np.floor(h)), int(np.ceil(h))
        if not np.isfinite(r[hi]):
            out.append(float("inf"))
        else:
            out.append(float(r[lo] + (h - lo) * (r[hi] - r[lo])))
    return out[0], out[1]


@pytest.mark.parametrize("level", [0.95, 0.90])
def test_finite_replicates_unchanged_and_equal_to_numpy(level):
    rng = np.random.default_rng(0)
    for n in (1000, 999, 37):
        r = rng.normal(size=n)
        new = ev.percentile_interval(r, level)
        assert new == _original(r, level)
        a = (1 - level) / 2
        assert new == pytest.approx(tuple(np.percentile(r, [100 * a, 100 * (1 - a)])), abs=1e-14)


def test_plus_inf_replicates_unchanged():
    rng = np.random.default_rng(1)
    r = rng.normal(size=1000)
    r[rng.choice(1000, 30, replace=False)] = np.inf          # upper tail infinite
    assert ev.percentile_interval(r) == _original(r)
    r2 = np.full(1000, np.inf)
    assert ev.percentile_interval(r2) == _original(r2) == (np.inf, np.inf)


def test_minus_inf_lower_endpoint_corrected():
    rng = np.random.default_rng(2)
    r = -np.abs(rng.normal(size=1000)) - 0.01                  # all finite replicates < 0
    r[rng.choice(1000, 40, replace=False)] = -np.inf           # lower tail -inf (model finite, reference +inf)
    lo, hi = ev.percentile_interval(r)
    assert lo == -np.inf and np.isfinite(hi) and hi < 0
    assert _original(r)[0] == np.inf                           # the historical defect
    assert ev.ci_excludes_zero(lo, hi)


def test_all_minus_inf():
    assert ev.percentile_interval(np.full(100, -np.inf)) == (-np.inf, -np.inf)


def test_ci_excludes_zero_flag():
    assert ev.ci_excludes_zero(0.1, 0.5) and ev.ci_excludes_zero(-0.5, -0.1)
    assert ev.ci_excludes_zero(-np.inf, -1e-3) and ev.ci_excludes_zero(1e-3, np.inf)
    assert not ev.ci_excludes_zero(-0.1, 0.1) and not ev.ci_excludes_zero(-np.inf, np.inf)
    assert not ev.ci_excludes_zero(np.nan, np.nan)


def test_nan_replicates_rejected():
    with pytest.raises(ValueError):
        ev.percentile_interval(np.array([0.0, np.nan, 1.0]))
