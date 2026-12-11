r"""Inputs of the unified benchmark: canonical Tier B rows, folds and the evaluation manifest.

Everything is read from the cached canonical dataset (development matches only) and verified
against both canonical manifests; final-test match ids are asserted absent at every step.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.sequence_models.canonical_task import TASK_VERSION, dataset_sha256, load_task_spec
from src.sequence_models.config_v2 import load_config_v2
from src.sequence_models.event_history import HistoryRows
from src.sequence_models.experiment_v2 import load_partition
from src.sequence_models.splits import FoldAssignment, LeakageError, assert_no_final_test, verify_folds
from src.utils.paths import PROJECT_ROOT

from .registry import FEATURES

BASELINE_DIR = PROJECT_ROOT / "results/canonical_baselines_actions15_360current_v1_2026-11-19"
ART_DIR = PROJECT_ROOT / "data/interim/unified_benchmark_audit"
OUT_DIR = PROJECT_ROOT / "results/unified_benchmark_audit_2026-12-07"


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    if a.dtype == object:
        return hashlib.sha256("\n".join(map(str, a.tolist())).encode()).hexdigest()
    return hashlib.sha256(a.tobytes()).hexdigest()


@dataclass
class Inputs:
    table: pd.DataFrame          # Tier B canonical observations (all, not only eligible)
    rows: HistoryRows            # eligible rows with 5-position window (ctx[:, 4] = e_t)
    folds: list[FoldAssignment]
    fold_of_row: np.ndarray
    final_test: list[int]
    tier_b: list[int]

    def ids(self, feature: str) -> np.ndarray:
        """(n, w) history ids e_{t-w+1}..e_t of feature configuration ``feature``."""
        return self.rows.ctx[:, 5 - FEATURES[feature].window:]


def load_inputs() -> Inputs:
    spec = load_task_spec()
    part = load_partition(load_config_v2())
    ddir = spec.path("dataset_dir")
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
    base_manifest = json.loads((BASELINE_DIR / "task_manifest.json").read_text(encoding="utf-8"))
    table = pd.read_parquet(ddir / "observations.parquet")
    assert_no_final_test(table["match_id"].unique().tolist(), part.final_test)
    if set(table["task_version"]) != {TASK_VERSION}:
        raise ValueError("dataset is not actions15_360current_v1")
    tb = table[table["tier"] == "tier_b"].reset_index(drop=True)
    for key, value in (("dataset_sha256_development", dataset_sha256(table.drop(columns="tier"))),
                       ("dataset_sha256_tier_b", dataset_sha256(tb))):
        if manifest[key] != value or base_manifest[key] != value:
            raise ValueError(f"{key} differs from the canonical manifest / the baseline run")
    if sorted(tb["match_id"].unique()) != sorted(part.tier_b):
        raise LeakageError("Tier B match set differs from the partition")
    payload = json.loads(spec.path("folds_file").read_text(encoding="utf-8"))
    folds = [FoldAssignment(int(f["fold_id"]), tuple(int(m) for m in f["train_match_ids"]),
                            tuple(int(m) for m in f["validation_match_ids"])) for f in payload["scenarioD15"]]
    verify_folds(folds, part.tier_b)
    for f in folds:
        assert_no_final_test(list(f.train_match_ids) + list(f.validation_match_ids), part.final_test)
    base_folds = json.loads((BASELINE_DIR / "split_manifest.json").read_text())["folds"]
    if [(f.fold_id, list(f.train_match_ids), list(f.validation_match_ids)) for f in folds] != \
            [(f["fold_id"], f["train_match_ids"], f["validation_match_ids"]) for f in base_folds]:
        raise LeakageError("outer folds differ from those of the canonical baseline run")
    rows = HistoryRows.from_table(tb, n_previous=4)
    fold_of_row = np.full(len(rows.y), -1)
    for f in folds:
        fold_of_row[rows.mask(f.validation_match_ids)] = f.fold_id
    if (fold_of_row < 0).any():
        raise LeakageError("an eligible row belongs to no validation fold")
    return Inputs(tb, rows, folds, fold_of_row, sorted(part.final_test), sorted(part.tier_b))


def build_manifest(inp: Inputs) -> pd.DataFrame:
    """Canonical evaluation manifest: one row per evaluation observation, in the row order every
    stored prediction file uses."""
    tb = inp.table
    e = tb["row_eligible"].to_numpy().astype(bool)
    elig = tb[e].reset_index(drop=True)
    if not np.array_equal(elig["event_id"].to_numpy(), inp.rows.event_id):
        raise RuntimeError("manifest row order differs from HistoryRows")
    ctx = inp.rows.ctx
    m = pd.DataFrame({
        "row_id": np.arange(len(elig), dtype=np.int64),
        "match_id": elig["match_id"].astype(np.int64), "period": elig["period"].astype(np.int64),
        "sequence_id": elig["sequence_id"], "seq_pos": elig["seq_pos"].astype(np.int64),
        "fold_id": inp.fold_of_row.astype(np.int64),
        "current_event_id": elig["event_id"], "current_index": elig["index"].astype(np.int64),
        "current_class_id": elig["symbol_id"].astype(np.int64), "current_class": elig["symbol"],
        "target_event_id": elig["target_event_id"], "target_class_id": elig["target_id"].astype(np.int64),
        "target_class": elig["target"], "target_has_360": elig["target_has_360"].astype(bool),
        "n_skipped_raw_events": elig["n_skipped_raw_events"].astype(np.int64),
        "e_tm4": ctx[:, 0], "e_tm3": ctx[:, 1], "e_tm2": ctx[:, 2], "e_tm1": ctx[:, 3], "e_t": ctx[:, 4],
    })
    if not np.array_equal(m["target_class_id"].to_numpy(), inp.rows.y) or not np.array_equal(m["e_t"], m["current_class_id"]):
        raise RuntimeError("manifest targets / current classes disagree with HistoryRows")
    return m
