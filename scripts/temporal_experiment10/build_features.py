"""Build the Experiment 10 temporal feature table ``temporal_v1`` (development Tier B rows only).

Writes (new files only; refuses to overwrite a table whose content hash differs):
  data/interim/temporal_experiment10/temporal_features.parquet          690,147 rows, row_id order
  data/interim/temporal_experiment10/temporal_features_manifest.json    content hash, column list, provenance
  results/temporal_features_experiment10_2026-12-15/feature_cards/temporal_feature_cards.csv  per-column statistics

Usage: .venv/bin/python scripts/temporal_experiment10/build_features.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.spatial_experiment8.data import load_canonical  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.temporal_experiment10 import features as TF  # noqa: E402

CARD_GROUP = {**{c: "T-CLOCK" for c in TF.CLOCK_COLUMNS}, **{c: "T-GAP" for c in TF.gap_columns(range(1, 5))},
              **{c: "T-TEMPO" for c in TF.TEMPO_COLUMNS}, **{c: "diagnostic" for c in TF.DIAGNOSTIC_COLUMNS}}


def cards(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in TF.ALL_MODEL_COLUMNS + TF.DIAGNOSTIC_COLUMNS:
        v = t[c].to_numpy(np.float64)
        f = v[np.isfinite(v)]
        rows.append({"column": c, "group": CARD_GROUP[c], "n": len(v), "n_missing": int((~np.isfinite(v)).sum()),
                     "share_zero": float((f == 0).mean()) if len(f) else np.nan,
                     "mean": float(f.mean()), "sd": float(f.std()), "min": float(f.min()),
                     "q01": float(np.quantile(f, .01)), "q50": float(np.quantile(f, .5)),
                     "q99": float(np.quantile(f, .99)), "max": float(f.max())})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    canon = load_canonical()
    t = D.build_temporal_table(canon)
    hashed = ["row_id", "current_event_id", "tau_s"] + TF.ALL_MODEL_COLUMNS + TF.DIAGNOSTIC_COLUMNS
    h = TF.array_sha256(t, hashed)
    D.ensure_dirs([D.ART_DIR, D.OUT_DIR / "feature_cards"])
    if D.FEATURE_MANIFEST.exists():
        old = json.loads(D.FEATURE_MANIFEST.read_text())
        if old["content_sha256"] != h:
            raise SystemExit(f"existing temporal table has a different content hash ({old['content_sha256']}); "
                             "refusing to overwrite (a new feature-set version is required)")
        print(f"table already built with identical content hash {h}; nothing written")
        return
    tmp = D.FEATURE_TABLE.with_suffix(".parquet.tmp")
    t.to_parquet(tmp, index=False)
    tmp.rename(D.FEATURE_TABLE)
    file_sha = hashlib.sha256(D.FEATURE_TABLE.read_bytes()).hexdigest()
    man = {"feature_set_version": TF.FEATURE_SET_VERSION, "task_version": "actions15_360current_v1",
           "n_rows": len(t), "content_sha256": h, "file_sha256": file_sha, "hashed_columns": hashed,
           "model_columns": TF.ALL_MODEL_COLUMNS, "diagnostic_columns": TF.DIAGNOSTIC_COLUMNS,
           "tau0_seconds": TF.TAU0_SECONDS, "nominal_period_seconds": TF.NOMINAL_PERIOD_SECONDS,
           "source_raw_cache": "data/interim/sequence_models/event_table_development_v2.pkl",
           "source_canonical": "data/interim/canonical_task/actions15_360current_v1/observations.parquet (Tier B)",
           "built": datetime.now().isoformat(timespec="seconds"), "seconds": time.perf_counter() - t0}
    D.FEATURE_MANIFEST.write_text(json.dumps(man, indent=1, default=str))
    cards(t).to_csv(D.OUT_DIR / "feature_cards" / "temporal_feature_cards.csv", index=False)
    print(json.dumps({k: man[k] for k in ("n_rows", "content_sha256", "file_sha256", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
