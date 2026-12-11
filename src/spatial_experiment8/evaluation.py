r"""Evaluation helpers of experiment 8 (the metric code itself is the unified benchmark's evaluator,
``src.unified_benchmark.evaluation``, imported unchanged).

- ``historical_predictions``: the six history-only baselines of the unified benchmark (XGB-H1/H2/H5
  from experiments 5/5B, MLR-H1/H2/H5 refitted by the unified benchmark), aligned to row_id order.
- ``assemble``: out-of-fold probabilities of one (arm, family, configuration) from its 5 verified
  fold checkpoints (refuses incomplete / unverifiable checkpoints).
- ``paired_bootstrap``: paired match-level bootstrap of a metric difference (same multiplicities,
  seed 7, as all canonical experiments). Delta_spatial = L(history-only) - L(history+spatial):
  positive = the spatial model has the lower (better) loss.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.unified_benchmark import evaluation as E
from src.utils.paths import PROJECT_ROOT

from .data import ART_DIR

K = 15
HIST = {
    ("XGB", "H1"): ("data/interim/xgboost_experiment5/oof_predictions.parquet", "XGB-F0__p"),
    ("XGB", "H2"): ("data/interim/xgboost_experiment5b/oof_predictions_h2.parquet", "XGB-H2__p"),
    ("XGB", "H5"): ("data/interim/xgboost_experiment5/oof_predictions.parquet", "XGB-H5__p"),
    ("MLR", "H1"): ("data/interim/unified_benchmark_audit/predictions/MLR_H1.parquet", "p"),
    ("MLR", "H2"): ("data/interim/unified_benchmark_audit/predictions/MLR_H2.parquet", "p"),
    ("MLR", "H5"): ("data/interim/unified_benchmark_audit/predictions/MLR_H5.parquet", "p"),
}


def historical_predictions(family: str, window: str, manifest: pd.DataFrame) -> np.ndarray:
    path, prefix = HIST[(family, window)]
    d = pd.read_parquet(PROJECT_ROOT / path)
    d = d.set_index("event_id").loc[manifest["current_event_id"].to_numpy()]
    if not np.array_equal(d["y"].to_numpy(), manifest["target_class_id"].to_numpy()) or \
            not np.array_equal(d["fold_id"].to_numpy(), manifest["fold_id"].to_numpy()):
        raise ValueError(f"{path}: rows / targets / folds do not match the canonical manifest")
    return d[[f"{prefix}{k}" for k in range(K)]].to_numpy(np.float64)


def checkpoint_root(arm: str, family: str, config: str) -> Path:
    return ART_DIR / "checkpoints" / arm / family / config.replace("+", "_")


# Accepted configuration hashes (code_changes.md section 4): the registered file before and after the
# 17:25 XGBoost early-stopping amendment. The pre-amendment hash is reproduced exactly by deleting the
# 7 amendment lines; it occurs only in MLR checkpoints (the amendment touches the xgboost section).
ACCEPTED_CONFIG_SHA256 = {
    "e61ae6e98e3532bd254c82f6fa58260ef496a0c4a9f415474d542365316b9479": {"MLR"},
    "a356251f491fac9ce7a30a5616881ae570e25f6b751f32c07613cd306cd1886b": {"MLR", "XGB"},
}
FEATURE_TABLE_SHA256 = "d6224a9a11df6eed1dc24d19639f0b574e577e0c619ff04195a33dda3bf0e798"


def assemble(arm: str, family: str, config: str, manifest: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    import hashlib
    P = np.full((len(manifest), K), np.nan)
    metas = []
    pos = pd.Series(np.arange(len(manifest)), index=manifest["row_id"].to_numpy())
    for k in range(5):
        d = checkpoint_root(arm, family, config) / f"fold{k}"
        meta = json.loads((d / "meta.json").read_text())
        p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
        if not meta.get("complete") or hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() != meta["proba_sha256"]:
            raise ValueError(f"{d}: incomplete or corrupted checkpoint")
        if family not in ACCEPTED_CONFIG_SHA256.get(meta.get("config_sha256"), set()):
            raise ValueError(f"{d}: unregistered configuration hash {meta.get('config_sha256')}")
        if meta.get("feature_table_sha256") != FEATURE_TABLE_SHA256:
            raise ValueError(f"{d}: feature table hash mismatch")
        idx = pos.loc[rid].to_numpy()
        if not (manifest["fold_id"].to_numpy()[idx] == k).all() or len(idx) != int((manifest["fold_id"] == k).sum()):
            raise ValueError(f"{d}: rows are not exactly outer fold {k}")
        P[idx] = p
        metas.append(meta)
    if np.isnan(P).any():
        raise ValueError(f"{arm}/{family}/{config}: rows without prediction")
    E.check_probabilities(P)
    return P, metas


def available(arm: str, family: str, config: str) -> bool:
    return all((checkpoint_root(arm, family, config) / f"fold{k}" / "meta.json").exists() for k in range(5))


def paired_bootstrap(y, p_a, p_b, groups, n_rep=1000, seed=7, level=0.95) -> dict:
    """Paired cluster bootstrap of metric(A) - metric(B) for strict NLL, clipped NLL, Brier, accuracy,
    macro-F1, weighted-F1. A = reference (history-only), B = comparison; a positive log-loss
    difference means B is better. Returns point estimates, CIs, share of replicates > 0 and the
    match-weighted (mean of per-match) NLL difference."""
    sa, sb = E.per_match(y, p_a, groups), E.per_match(y, p_b, groups)
    if not np.array_equal(sa["matches"], sb["matches"]):
        raise ValueError("different match sets")
    mult = E.multiplicities(len(sa["matches"]), n_rep, seed)
    ra, rb = E.replicate_metrics(sa, mult), E.replicate_metrics(sb, mult)
    ones = np.ones((1, len(sa["matches"])))
    pa, pb = E.replicate_metrics(sa, ones), E.replicate_metrics(sb, ones)
    out = {"n_matches": len(sa["matches"]), "n_rows": len(y), "replicates": n_rep, "seed": seed}
    for m in ("strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1"):
        d = ra[m] - rb[m]
        out[f"{m}_diff"] = float(pa[m][0] - pb[m][0])
        lo, hi = E.percentile_interval(d, level) if np.isfinite(d).all() else (np.nan, np.nan)
        out[f"{m}_diff_ci_low"], out[f"{m}_diff_ci_high"] = lo, hi
        out[f"{m}_share_replicates_positive"] = float((d > 0).mean())
        out[f"{m}_share_replicates_nonpositive"] = float((d <= 0).mean())
        # two-sided percentile-bootstrap p-value approximation, resolution 1/n_rep
        out[f"{m}_p_two_sided"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) \
            if np.isfinite(d).all() else np.nan
        out[f"{m}_bootstrap_se"] = float(np.std(d, ddof=1)) if np.isfinite(d).all() else np.nan
    per_a = sa["nll_finite"] / sa["n"]
    per_b = sb["nll_finite"] / sb["n"]
    out["match_weighted_nll_diff"] = float(np.mean(per_a - per_b))
    out["share_matches_improved"] = float(np.mean(per_a - per_b > 0))
    return out
