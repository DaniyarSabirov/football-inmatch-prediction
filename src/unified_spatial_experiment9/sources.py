"""Where every benchmark cell's out-of-fold predictions live, and how they are loaded and verified.

Sources:
- ``exp9``   : experiment-9 checkpoints (``common.CKPT/<arm>/<variant>/<config>/fold<k>``);
- ``exp8``   : experiment-8 checkpoints (XGB / MLR, primary arm), verified by experiment 8's ``assemble``
               (complete flag, probability SHA-256, accepted configuration hash, feature-table hash, exact
               outer-fold rows) - re-used only after ``verify_reuse.py`` has passed;
- ``unified``: unified-benchmark prediction files (FREQ, MARKOV, NB on H1/H2/H5), aligned by event id with
               targets and folds checked against the canonical manifest.
Every loader returns (P, info) in canonical row order (``row_id``) and validates the probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.unified_benchmark import evaluation as E
from src.utils.paths import PROJECT_ROOT

from . import common as C
from . import registry as R

UNIFIED_PRED = PROJECT_ROOT / "data/interim/unified_benchmark_audit/predictions"
UNIFIED_FILES = {("FREQ", "none"): "FREQ_H1", ("MARKOV", "H1"): "MARKOV_H1", ("MARKOV", "H2"): "MARKOV_H2",
                 ("MARKOV", "H5"): "MARKOV_H5", ("NB", "H1"): "NB_H1", ("NB", "H2"): "NB_H2", ("NB", "H5"): "NB_H5"}


def exp8_configs() -> set[str]:
    cfg = R.load_config()
    return set(yaml.safe_load((PROJECT_ROOT / cfg["experiment8_config"]).read_text())["configurations"])


def source_of(variant: str, config: str, arm: str = "primary") -> str:
    if arm == "primary" and (variant, config) in UNIFIED_FILES:
        return "unified"
    if arm == "primary" and variant in ("XGB", "MLR") and config in exp8_configs():
        return "exp8"
    return "exp9"


def load_unified(variant: str, config: str, manifest: pd.DataFrame) -> tuple[np.ndarray, dict]:
    name = UNIFIED_FILES[(variant, config)]
    d = pd.read_parquet(UNIFIED_PRED / f"{name}.parquet")
    d = d.set_index("event_id").loc[manifest["current_event_id"].to_numpy()]
    if not np.array_equal(d["y"].to_numpy(), manifest["target_class_id"].to_numpy()):
        raise ValueError(f"{name}: targets differ from the canonical manifest")
    if not np.array_equal(d["fold_id"].to_numpy(), manifest["fold_id"].to_numpy()):
        raise ValueError(f"{name}: folds differ from the canonical manifest")
    if not np.array_equal(d["match_id"].to_numpy(), manifest["match_id"].to_numpy()):
        raise ValueError(f"{name}: matches differ")
    P = d[[f"p{k}" for k in range(C.K)]].to_numpy(np.float64)
    E.check_probabilities(P)
    return P, {"source": "unified", "file": str((UNIFIED_PRED / f"{name}.parquet").relative_to(PROJECT_ROOT)),
               "file_sha256": C.sha256_file(UNIFIED_PRED / f"{name}.parquet")}


def load_exp8(variant: str, config: str, manifest: pd.DataFrame) -> tuple[np.ndarray, dict]:
    from src.spatial_experiment8 import evaluation as E8
    P, metas = E8.assemble("primary", variant, config, manifest)
    return P, {"source": "exp8", "metas": metas}


def load_exp9(variant: str, config: str, manifest: pd.DataFrame, arm: str = "primary") -> tuple[np.ndarray, dict]:
    P, metas, _ = C.assemble(arm, variant, config, manifest)
    E.check_probabilities(P)
    if any(m.get("smoke") for m in metas):
        raise ValueError("smoke checkpoint in the benchmark")
    return P, {"source": "exp9", "metas": metas}


def load(variant: str, config: str, manifest: pd.DataFrame, arm: str = "primary") -> tuple[np.ndarray, dict]:
    s = source_of(variant, config, arm)
    if s == "unified":
        return load_unified(variant, config, manifest)
    if s == "exp8":
        return load_exp8(variant, config, manifest)
    return load_exp9(variant, config, manifest, arm)


def available(variant: str, config: str, manifest: pd.DataFrame, arm: str = "primary") -> bool:
    s = source_of(variant, config, arm)
    if s != "exp9":
        return True
    fold = manifest["fold_id"].to_numpy()
    return all(C.is_complete(C.ckpt_dir(arm, variant, config, k), int((fold == k).sum())) for k in range(5))


__all__ = ["source_of", "load", "available", "load_unified", "load_exp8", "load_exp9", "UNIFIED_FILES"]
