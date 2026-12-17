r"""Experiment 10 temporal (physical-time) features, feature set ``temporal_v1``.

Notation (docs/mathematical_notation_standard.md): t is the position of the current canonical observation
e_t in its sequence (one match period, StatsBomb ``index`` order); tau_t is the period-relative timestamp of
e_t in seconds; the window H_t^{(w)} = (e_{t-w+1}, ..., e_t) is oldest first; gaps are lag-indexed,

    Delta tau_{t,i} = tau_{t-i+1} - tau_{t-i},   i = 1, ..., 4     (i = 1 is the most recent gap),

computed between CANONICAL observations of the same sequence (the same predecessors that define H_w).

Information cutoff: everything is a function of e_t's own timestamp and of canonical observations that
precede e_t in StatsBomb index order within the same match period. No record with a larger index, no
duration, no possession field, no actual period length is read. Windows and counts are defined by index
order (position), never by "timestamp <= tau_t" (7.9 % of eligible rows have a LATER record with an equal or
earlier timestamp).

Columns (registered in configs/temporal_features_experiment10_v1.yaml):

T-CLOCK (current time only)
  t_period_2, t_period_3, t_period_4   one-hot period of e_t (period 1 = reference; period 5 never occurs)
  t_tau_s                              tau_t
  t_in_stoppage                        1[tau_t > nu_p], nu_p = 2700 s (p = 1, 2), 900 s (p = 3, 4) (NOMINAL length)
  t_stoppage_elapsed_s                 max(0, tau_t - nu_p)
T-GAP (lag i = 1..4; a configuration H_w uses lags 1..w-1 only: aligned design B)
  t_gap_lag{i}_log    ell_{t,i} = log(1 + Delta tau_{t,i} / tau_0), tau_0 = 1 s; NaN if e_{t-i} does not exist
  t_gap_lag{i}_zero   1[Delta tau_{t,i} = 0]; 0 if the gap is missing (missing != zero, see the feature cards)
T-TEMPO (exploratory only; not in the pilot)
  t_nprev_{W}s        number of canonical observations of the same sequence with position < t and
                      tau >= tau_t - W (W = 5, 10, 30 s)
  t_exposure_{W}s     min(W, tau_t)   (time since the period start available to the count)
Diagnostics (never model inputs)
  t_gap_lag{i}_s      Delta tau_{t,i} in seconds (NaN if missing)
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

FEATURE_SET_VERSION = "temporal_v1"
TAU0_SECONDS = 1.0
NOMINAL_PERIOD_SECONDS = {1: 2700.0, 2: 2700.0, 3: 900.0, 4: 900.0}
MAX_LAG = 4
TEMPO_WINDOWS = (5, 10, 30)

CLOCK_COLUMNS = ["t_period_2", "t_period_3", "t_period_4", "t_tau_s", "t_in_stoppage", "t_stoppage_elapsed_s"]


def gap_columns(lags) -> list[str]:
    cols = []
    for i in lags:
        cols += [f"t_gap_lag{i}_log", f"t_gap_lag{i}_zero"]
    return cols


TEMPO_COLUMNS = [f"t_nprev_{W}s" for W in TEMPO_WINDOWS] + [f"t_exposure_{W}s" for W in TEMPO_WINDOWS]
DIAGNOSTIC_COLUMNS = [f"t_gap_lag{i}_s" for i in range(1, MAX_LAG + 1)]
ALL_MODEL_COLUMNS = CLOCK_COLUMNS + gap_columns(range(1, MAX_LAG + 1)) + TEMPO_COLUMNS


def temporal_columns(window: int, design: str = "B", groups: tuple[str, ...] = ("T-CLOCK", "T-GAP")) -> list[str]:
    """Model input columns of the temporal block for a history window ``window``.

    Design B (aligned, primary): T-GAP uses lags 1..w-1 (H1: none). Design C (``design="C5"``): lags 1..4
    regardless of w (exploratory probe, written H_w+T^(5))."""
    if design == "B":
        lags = range(1, window)
    elif design == "C5":
        lags = range(1, MAX_LAG + 1)
    else:
        raise ValueError(design)
    cols: list[str] = []
    if "T-CLOCK" in groups:
        cols += CLOCK_COLUMNS
    if "T-GAP" in groups:
        cols += gap_columns(lags)
    if "T-TEMPO" in groups:
        cols += TEMPO_COLUMNS
    unknown = set(groups) - {"T-CLOCK", "T-GAP", "T-TEMPO"}
    if unknown:
        raise KeyError(f"unknown temporal groups {unknown}")
    return cols


def gap_log(delta: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(delta, dtype=np.float64) / TAU0_SECONDS)


def sequence_features(tau: np.ndarray, period: int) -> dict[str, np.ndarray]:
    """Features of every observation of ONE sequence (rows in StatsBomb index order).

    Row t uses only tau[0..t] (and the constant period): the function is prefix-invariant by construction."""
    tau = np.asarray(tau, dtype=np.float64)
    n = len(tau)
    if period not in NOMINAL_PERIOD_SECONDS:
        raise ValueError(f"period {period} is not part of the canonical task")
    if n and not np.isfinite(tau).all():
        raise ValueError("missing timestamp in a canonical sequence")
    out: dict[str, np.ndarray] = {}
    for p in (2, 3, 4):
        out[f"t_period_{p}"] = np.full(n, float(period == p))
    nu = NOMINAL_PERIOD_SECONDS[period]
    out["t_tau_s"] = tau.copy()
    out["t_in_stoppage"] = (tau > nu).astype(np.float64)
    out["t_stoppage_elapsed_s"] = np.maximum(0.0, tau - nu)
    for i in range(1, MAX_LAG + 1):
        g = np.full(n, np.nan)
        if n > i - 1:
            # Delta tau_{t,i} = tau_{t-i+1} - tau_{t-i}, defined for t >= i
            g[i:] = tau[1:n - i + 1] - tau[0:n - i] if n > i else g[i:]
        if (g[np.isfinite(g)] < 0).any():
            raise ValueError("negative gap between canonical observations (index order and time disagree)")
        out[f"t_gap_lag{i}_s"] = g
        out[f"t_gap_lag{i}_log"] = gap_log(g)
        out[f"t_gap_lag{i}_zero"] = np.where(np.isfinite(g), (g == 0).astype(np.float64), 0.0)
    # T-TEMPO: earlier positions j < t with tau_j >= tau_t - W (index-based population; running maximum guards
    # the search against any non-monotone timestamp, although none occur among canonical observations)
    run = np.maximum.accumulate(tau) if n else tau
    pos = np.arange(n)
    for W in TEMPO_WINDOWS:
        lo = np.searchsorted(run, tau - W, side="left")
        out[f"t_nprev_{W}s"] = np.maximum(0, pos - np.minimum(lo, pos)).astype(np.float64)
        out[f"t_exposure_{W}s"] = np.minimum(float(W), tau)
    return out


def build_feature_frame(observations: pd.DataFrame, tau_by_event: pd.Series) -> pd.DataFrame:
    """Temporal features for EVERY canonical observation of ``observations`` (any set of whole sequences).

    ``observations``: canonical table rows (columns match_id, period, sequence_id, seq_pos, index, event_id);
    ``tau_by_event``: period-relative timestamp in seconds indexed by raw event_id.
    Returns a frame with the keys and all feature columns, in the input row order."""
    obs = observations[["match_id", "period", "sequence_id", "seq_pos", "index", "event_id"]].copy()
    obs["_row"] = np.arange(len(obs))
    obs["tau"] = obs["event_id"].map(tau_by_event)
    if obs["tau"].isna().any():
        raise ValueError(f"{int(obs['tau'].isna().sum())} canonical observations without a timestamp")
    obs = obs.sort_values(["match_id", "period", "seq_pos"], kind="stable")
    if obs.groupby("sequence_id")[["match_id", "period"]].nunique().gt(1).any().any():
        raise ValueError("a sequence crosses a match or a period")
    idx = obs["index"].to_numpy()
    same = obs["sequence_id"].to_numpy()[1:] == obs["sequence_id"].to_numpy()[:-1]
    if (np.diff(idx)[same] <= 0).any():
        raise ValueError("observations are not in increasing StatsBomb index order")
    cols = {c: np.empty(len(obs)) for c in ALL_MODEL_COLUMNS + DIAGNOSTIC_COLUMNS}
    tau = obs["tau"].to_numpy(np.float64)
    period = obs["period"].to_numpy()
    for _, ix in obs.groupby("sequence_id", sort=False).indices.items():
        f = sequence_features(tau[ix], int(period[ix[0]]))
        for c in cols:
            cols[c][ix] = f[c]
    res = obs[["_row", "match_id", "period", "sequence_id", "seq_pos", "index", "event_id", "tau"]].copy()
    for c, v in cols.items():
        res[c] = v
    res = res.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    return res


def array_sha256(frame: pd.DataFrame, columns: list[str]) -> str:
    """Content hash (column names + float64 bytes; NaN-stable) used for the determinism test."""
    h = hashlib.sha256()
    for c in columns:
        h.update(c.encode())
        v = np.ascontiguousarray(frame[c].to_numpy())
        if v.dtype == object:
            h.update("\n".join(map(str, v.tolist())).encode())
        else:
            h.update(np.ascontiguousarray(v.astype(np.float64) if v.dtype.kind == "f" else v).tobytes())
    return h.hexdigest()
