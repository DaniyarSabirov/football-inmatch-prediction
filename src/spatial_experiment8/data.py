r"""Inputs of experiment 8: canonical rows, folds, history windows and the spatial feature table.

The canonical rows, outer folds and history windows are taken from the unified benchmark's
verified loader (``src.unified_benchmark.data.load_inputs``; imported unchanged), and the rebuilt
manifest is checked against the stored ``canonical_evaluation_manifest.parquet`` of the unified
benchmark, so every experiment-8 prediction file uses the identical 690,147 rows in the identical
order (``row_id``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.sequence_models.splits import LeakageError, assert_no_final_test
from src.unified_benchmark.data import Inputs, build_manifest, load_inputs
from src.utils.paths import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "results" / "spatial_features_experiment8_2026-12-08"
ART_DIR = PROJECT_ROOT / "data" / "interim" / "spatial_features_experiment8"
FEATURE_TABLE = ART_DIR / "spatial_features.parquet"
UNIFIED_MANIFEST = PROJECT_ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
N_ROWS = 690_147


@dataclass
class Canonical:
    inputs: Inputs
    manifest: pd.DataFrame          # one row per evaluation observation (row_id order)
    final_test: list[int]

    @property
    def y(self) -> np.ndarray:
        return self.manifest["target_class_id"].to_numpy(np.int64)

    @property
    def fold(self) -> np.ndarray:
        return self.manifest["fold_id"].to_numpy(np.int64)

    @property
    def match(self) -> np.ndarray:
        return self.manifest["match_id"].to_numpy(np.int64)

    def history_ids(self, window: int) -> np.ndarray:
        """(n, w) class ids e_{t-w+1}..e_t (<START> = 15 before the sequence start); w = 0 gives (n, 0)."""
        return self.inputs.ids(f"H{window}") if window else np.zeros((len(self.manifest), 0), dtype=np.int64)


def load_canonical() -> Canonical:
    inp = load_inputs()
    m = build_manifest(inp)
    stored = pd.read_parquet(UNIFIED_MANIFEST)
    if len(m) != N_ROWS or not m.equals(stored[m.columns]):
        raise LeakageError("rebuilt canonical manifest differs from the unified benchmark's stored manifest")
    assert_no_final_test(m["match_id"].unique().tolist(), inp.final_test)
    return Canonical(inp, m, inp.final_test)


def load_feature_table(path=FEATURE_TABLE, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """Spatial feature table in row_id order; verified against the canonical manifest."""
    f = pd.read_parquet(path)
    if manifest is not None:
        if len(f) != len(manifest) or not np.array_equal(f["row_id"].to_numpy(), manifest["row_id"].to_numpy()) \
                or not np.array_equal(f["current_event_id"].to_numpy(), manifest["current_event_id"].to_numpy()):
            raise LeakageError("feature table rows are not aligned with the canonical manifest")
    return f
