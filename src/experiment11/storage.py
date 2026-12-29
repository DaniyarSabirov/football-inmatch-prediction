"""Experiment 11: probability storage without silent underflow (fix of decision log #23).

`safe_proba_array(p, prefer="float32")` returns the array to save:
  * float32 ONLY if the cast is safe for scoring: every strictly positive float64 value stays a NORMAL float32 number
    (>= float32 tiny = 1.1754944e-38; no underflow to 0 and no subnormal precision loss) and the largest relative
    rounding error is <= 2**-23. The cast is ROUNDED, not lossless: round-to-nearest gives a relative error <= 2**-24,
    i.e. at most about 6e-8 nats per row in -ln p (errata X8);
  * otherwise float64 (unchanged).
The reason for the choice is returned, so writers can record it in their metadata. Exact zeros stay zeros in both
dtypes (e.g. unsmoothed random-forest probabilities).
"""
from __future__ import annotations

import numpy as np

F32_TINY = float(np.finfo(np.float32).tiny)


def safe_proba_array(p: np.ndarray, prefer: str = "float32") -> tuple[np.ndarray, str]:
    p = np.asarray(p, dtype=np.float64)
    if prefer == "float64":
        return p, "float64 requested"
    pos = p[p > 0]
    if pos.size and pos.min() < F32_TINY:
        return p, f"float64: smallest positive value {pos.min():.3g} < float32 normal minimum {F32_TINY:.3g}"
    q = p.astype(np.float32)
    if pos.size:
        rel = np.abs(q[p > 0].astype(np.float64) - pos) / pos
        if rel.max() > 2.0 ** -23:
            return p, f"float64: float32 relative rounding error {rel.max():.3g}"
    if ((q == 0) & (p > 0)).any():                       # defensive; implied by the first check
        return p, "float64: float32 cast creates zeros"
    return q, "float32 (rounded; no underflow, relative error <= 2**-23)"


__all__ = ["safe_proba_array", "F32_TINY"]
