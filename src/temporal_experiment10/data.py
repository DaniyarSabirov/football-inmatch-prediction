r"""Experiment 10 inputs: canonical rows (experiment 8's verified loader, unchanged), the experiment-8 spatial
feature table (hash-verified, experiment 9's loader) and the temporal feature table ``temporal_v1``.

The temporal table has one row per evaluation observation in the canonical ``row_id`` order (690,147 rows),
built from the Tier B canonical observations and the development raw-event timestamps
(``event_table_development_v2.pkl`` via ``experiment_v2.load_development_events``; final-test matches are
refused by that loader and asserted absent again here).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.sequence_models.splits import LeakageError, assert_no_final_test
from src.utils.paths import PROJECT_ROOT

from . import features as TF

CONFIG_PATH = PROJECT_ROOT / "configs/temporal_features_experiment10_v1.yaml"
OUT_DIR = PROJECT_ROOT / "results/temporal_features_experiment10_2026-12-15"
ART_DIR = PROJECT_ROOT / "data/interim/temporal_experiment10"
FEATURE_TABLE = ART_DIR / "temporal_features.parquet"
FEATURE_MANIFEST = ART_DIR / "temporal_features_manifest.json"
N_ROWS = 690_147


def raw_timestamps(match_ids: list[int], final_test: list[int]) -> pd.Series:
    """Period-relative timestamp (s) per raw event_id of the given development matches."""
    from src.sequence_models.config_v2 import load_config_v2
    from src.sequence_models.experiment_v2 import load_development_events, load_partition
    assert_no_final_test(list(match_ids), final_test)
    part = load_partition(load_config_v2())
    ev = load_development_events(load_config_v2(), part, list(match_ids))
    assert_no_final_test(ev["match_id"].unique().tolist(), part.final_test)
    if ev["t_seconds"].isna().any():
        raise ValueError("raw records without a parsed timestamp")
    return ev.set_index("event_id")["t_seconds"].astype(np.float64)


def build_temporal_table(canon) -> pd.DataFrame:
    """Temporal features of the 690,147 evaluation rows, aligned to ``canon.manifest`` (row_id order)."""
    tb = canon.inputs.table                                   # all Tier B canonical observations
    assert_no_final_test(tb["match_id"].unique().tolist(), canon.final_test)
    tau = raw_timestamps(sorted(tb["match_id"].unique().tolist()), canon.final_test)
    full = TF.build_feature_frame(tb, tau)
    full["row_eligible"] = tb["row_eligible"].to_numpy().astype(bool)
    elig = full[full["row_eligible"]].reset_index(drop=True)
    man = canon.manifest
    if len(elig) != len(man) or not np.array_equal(elig["event_id"].to_numpy(), man["current_event_id"].to_numpy()) \
            or not np.array_equal(elig["index"].to_numpy(), man["current_index"].to_numpy()):
        raise LeakageError("temporal rows are not aligned with the canonical evaluation manifest")
    out = pd.DataFrame({"row_id": man["row_id"].to_numpy(), "current_event_id": man["current_event_id"].to_numpy(),
                        "match_id": man["match_id"].to_numpy(), "period": man["period"].to_numpy(),
                        "current_index": man["current_index"].to_numpy(), "tau_s": elig["tau"].to_numpy()})
    for c in TF.ALL_MODEL_COLUMNS + TF.DIAGNOSTIC_COLUMNS:
        out[c] = elig[c].to_numpy(np.float64)
    return out


def load_temporal_table(manifest: pd.DataFrame, verify_hash: bool = True) -> pd.DataFrame:
    t = pd.read_parquet(FEATURE_TABLE)
    if len(t) != len(manifest) or not np.array_equal(t["row_id"].to_numpy(), manifest["row_id"].to_numpy()) \
            or not np.array_equal(t["current_event_id"].to_numpy(), manifest["current_event_id"].to_numpy()):
        raise LeakageError("temporal feature table rows are not aligned with the canonical manifest")
    if verify_hash:
        m = json.loads(FEATURE_MANIFEST.read_text())
        h = TF.array_sha256(t, m["hashed_columns"])
        if h != m["content_sha256"]:
            raise LeakageError("temporal feature table content hash differs from its manifest")
    return t


def load_all(features: bool = True):
    """(canonical, merged spatial + temporal feature frame) in row_id order."""
    from src.unified_spatial_experiment9.common import load_inputs
    canon, feats = load_inputs(features=features)
    temp = load_temporal_table(canon.manifest)
    if feats is None:
        feats = canon.manifest[["row_id", "current_event_id"]].copy()
    for c in TF.ALL_MODEL_COLUMNS:
        feats[c] = temp[c].to_numpy(np.float64)
    return canon, feats


def ensure_dirs(paths: list[Path]) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
