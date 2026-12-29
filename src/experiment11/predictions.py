"""Experiment 11: read-only, independently verified access to the saved out-of-fold (OOF) predictions.

Every benchmark cell (family, configuration) of the canonical task ``actions15_360current_v1`` stores OOF
probabilities either as
  * a unified-benchmark parquet (``event_id``, ``fold_id``, ``y``, ``p0..p14``), or
  * per-fold checkpoint directories ``fold<k>/{proba.npy,row_id.npy,meta.json}`` (experiments 8, 9 and 10).

This module re-implements loading and verification WITHOUT importing the experiment loaders, so that it can serve
as an independent check of provenance and alignment:
  * rows are put in canonical manifest order (``row_id`` = 0..690146);
  * each fold's rows must be exactly the manifest rows of that fold (no missing, no duplicate, no foreign row);
  * the union over folds must cover all 690,147 rows exactly once;
  * targets / folds / matches (parquet sources) must equal the manifest;
  * ``meta.json`` must say ``complete`` and not ``smoke``; if a ``proba_sha256`` is recorded, it is re-computed;
  * probabilities must be finite, non-negative and sum to 1 within 1e-6 (column order = canonical class ids 0..14).
Nothing is written to any experiment directory.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
K = 15
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed",
           "Pressure", "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]
MANIFEST = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
UNIFIED = ROOT / "data/interim/unified_benchmark_audit/predictions"
CKPT_ROOTS = {
    "exp8": ROOT / "data/interim/spatial_features_experiment8/checkpoints/primary",
    "exp9": ROOT / "data/interim/unified_spatial_experiment9/checkpoints/primary",
    "exp10": ROOT / "data/interim/temporal_experiment10/checkpoints/primary",
}
N_ROWS = 690147
# experiments 5-7 (canonical task): one wide parquet per experiment, columns <MODEL>__p<k>
WIDE_FILES = {
    "exp5": ROOT / "data/interim/xgboost_experiment5/oof_predictions.parquet",
    "exp5b": ROOT / "data/interim/xgboost_experiment5b/oof_predictions_h2.parquet",
    "exp6a": ROOT / "data/interim/logistic_h5_experiment6a/oof_predictions_mlr_h5.parquet",
    "exp6b": ROOT / "data/interim/mlp_h5_experiment6b/oof_predictions_mlp_h5.parquet",
    "exp6c": ROOT / "data/interim/lstm_h5_experiment6c/oof_predictions_lstm_h5.parquet",
    "exp7": ROOT / "data/interim/random_forest_h5_experiment7/oof_predictions_rf_h5.parquet",
}
WIDE_CONFIG = {"frequency": "none", "markov1": "H1", "markov2": "H2", "logistic_F0": "H1", "XGB-F0": "H1",
               "XGB-H5": "H5", "XGB-H2": "H2", "MLR-H5": "H5", "MLP-H5": "H5", "LSTM-H5": "H5", "RF-H5": "H5"}


class AlignmentError(RuntimeError):
    pass


def load_manifest(columns: list[str] | None = None) -> pd.DataFrame:
    m = pd.read_parquet(MANIFEST, columns=columns)
    if "row_id" in m and not np.array_equal(m["row_id"].to_numpy(), np.arange(len(m))):
        raise AlignmentError("manifest row_id is not 0..n-1")
    if len(m) != N_ROWS:
        raise AlignmentError(f"manifest has {len(m)} rows, expected {N_ROWS}")
    return m


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Cell:
    source: str          # unified | exp8 | exp9 | exp10
    family: str          # directory / file family label (e.g. XGB, MLR, LSTM__seed1, RF__mix_prior)
    config: str          # canonical configuration label with '+' (e.g. H5+S-GEO, H5+S+T)
    path: Path
    meta: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.family}|{self.config}"


def _cfg_from_dir(name: str) -> str:
    return name.replace("_", "+")


def discover() -> list[Cell]:
    cells: list[Cell] = []
    for f in sorted(UNIFIED.glob("*.parquet")):
        stem = f.stem
        fam, rest = stem.split("_", 1)
        cfg, _, var = rest.partition("__")
        if fam == "FREQ":
            cfg = "none"
        cells.append(Cell("unified", fam + (f"__{var}" if var else ""), cfg, f))
    for src, f in WIDE_FILES.items():
        if f.exists():
            import pyarrow.parquet as pq
            names = pq.read_schema(f).names
            for prefix in sorted({c.split("__p")[0] for c in names if "__p" in c}):
                cells.append(Cell(src, prefix, WIDE_CONFIG.get(prefix, prefix), f))
    for src, root in CKPT_ROOTS.items():
        if not root.exists():
            continue
        for fam_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for cfg_dir in sorted(p for p in fam_dir.iterdir() if p.is_dir()):
                if all((cfg_dir / f"fold{k}" / "proba.npy").exists() for k in range(5)):
                    cells.append(Cell(src, fam_dir.name, _cfg_from_dir(cfg_dir.name), cfg_dir))
    return cells


def load(cell: Cell, manifest: pd.DataFrame, verify_sha: bool = False) -> tuple[np.ndarray, dict]:
    """Return (P, info): P has shape (690147, 15) in manifest row order. Raises AlignmentError on any defect."""
    info: dict = {"source": cell.source, "path": str(cell.path.relative_to(ROOT))}
    fold = manifest["fold_id"].to_numpy()
    if cell.source == "unified" or cell.source in WIDE_FILES:
        if cell.source == "unified":
            d = pd.read_parquet(cell.path)
        else:
            cols = ["event_id", "match_id", "fold_id", "y"] + [f"{cell.family}__p{k}" for k in range(K)]
            d = pd.read_parquet(cell.path, columns=cols).rename(columns={f"{cell.family}__p{k}": f"p{k}" for k in range(K)})
        if d["event_id"].duplicated().any():
            raise AlignmentError(f"{cell.key}: duplicate event ids")
        d = d.set_index("event_id")
        if not d.index.isin(manifest["current_event_id"]).all() or len(d) != N_ROWS:
            raise AlignmentError(f"{cell.key}: rows differ from the manifest")
        d = d.loc[manifest["current_event_id"].to_numpy()]
        for col, mcol in (("y", "target_class_id"), ("fold_id", "fold_id"), ("match_id", "match_id")):
            if not np.array_equal(d[col].to_numpy(), manifest[mcol].to_numpy()):
                raise AlignmentError(f"{cell.key}: {col} differs from the manifest")
        P = d[[f"p{k}" for k in range(K)]].to_numpy(np.float64)
    else:
        P = np.full((N_ROWS, K), np.nan)
        seen = np.zeros(N_ROWS, dtype=np.int64)
        metas = []
        for k in range(5):
            fd = cell.path / f"fold{k}"
            r = np.load(fd / "row_id.npy")
            p = np.load(fd / "proba.npy")
            meta = json.loads((fd / "meta.json").read_text()) if (fd / "meta.json").exists() else {}
            if meta and (not meta.get("complete", True) or meta.get("smoke", False)):
                raise AlignmentError(f"{cell.key} fold {k}: incomplete or smoke checkpoint")
            # writers hash the C-contiguous array bytes (not the .npy file): run_training.py:83, common.py:187
            if verify_sha and meta.get("proba_sha256") and \
                    hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() != meta["proba_sha256"]:
                raise AlignmentError(f"{cell.key} fold {k}: proba sha256 differs from meta")
            expect = np.flatnonzero(fold == k)
            if p.shape != (len(r), K) or not np.array_equal(np.sort(r), expect):
                raise AlignmentError(f"{cell.key} fold {k}: rows are not exactly the manifest fold rows")
            if meta.get("validation_rows") not in (None, len(r)):
                raise AlignmentError(f"{cell.key} fold {k}: meta validation_rows mismatch")
            P[r] = p
            seen[r] += 1
            metas.append({kk: meta.get(kk) for kk in ("train_rows", "validation_rows", "finished",
                                                       "configuration", "family", "replicate")})
        if not (seen == 1).all():
            raise AlignmentError(f"{cell.key}: OOF coverage is not exactly once per row")
        info["meta"] = metas
        tr = [m.get("train_rows") for m in metas]
        if all(t is not None for t in tr):
            info["train_rows"] = tr
            info["train_plus_val_equals_total"] = all(int(t) + int((fold == k).sum()) == N_ROWS
                                                      for k, t in enumerate(tr))
    if not np.isfinite(P).all():
        raise AlignmentError(f"{cell.key}: non-finite probabilities")
    if (P < 0).any():
        raise AlignmentError(f"{cell.key}: negative probabilities")
    dev = float(np.abs(P.sum(1) - 1).max())
    if dev > 1e-6:
        raise AlignmentError(f"{cell.key}: row sums deviate by {dev}")
    info["max_row_sum_deviation"] = dev
    info["n_exact_zero_entries"] = int((P == 0).sum())
    return P, info


__all__ = ["Cell", "discover", "load", "load_manifest", "CLASSES", "K", "N_ROWS", "AlignmentError"]
