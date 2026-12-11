"""Build the experiment-8 spatial feature table for the 690,147 canonical Tier B rows.

- Inputs are verified through the unified benchmark's loader (canonical dataset hashes, Tier B
  match set, experiment-2 folds, final-test absence) and the stored canonical evaluation manifest.
- Features are extracted per match from the RAW development files (never the final test) with
  ``src.spatial_experiment8.extraction.extract_match`` (causal orientation + causal identity).
- Output (git-ignored): data/interim/spatial_features_experiment8/spatial_features.parquet, one row
  per canonical row_id in manifest order; refuses to overwrite an existing table.

Usage: python -u scripts/spatial_experiment8/build_features.py [--workers 4] [--matches N (smoke test)]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spatial_experiment8.data import ART_DIR, FEATURE_TABLE, OUT_DIR, load_canonical  # noqa: E402
from src.spatial_experiment8.extraction import extract_match, load_raw_match  # noqa: E402
from src.spatial_experiment8 import progress  # noqa: E402

_FINAL: list[int] = []
_IDS: dict[int, set] = {}


def _init(final_test, ids_by_match):
    global _FINAL, _IDS
    _FINAL, _IDS = final_test, ids_by_match


def _one(match_id: int) -> tuple[int, pd.DataFrame, float]:
    t0 = time.perf_counter()
    events, frames = load_raw_match(match_id, _FINAL)
    df = extract_match(events, frames, _IDS[match_id])
    df.insert(0, "match_id", match_id)
    return match_id, df, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--matches", type=int, default=0, help="smoke test on the first N Tier B matches (separate file)")
    args = ap.parse_args()
    smoke = args.matches > 0
    out = ART_DIR / ("smoke_spatial_features.parquet" if smoke else FEATURE_TABLE.name)
    if out.exists() and not smoke:
        raise SystemExit(f"{out} exists; refusing to overwrite (delete it explicitly to rebuild)")
    canon = load_canonical()
    manifest = canon.manifest
    match_ids = sorted(manifest["match_id"].unique().tolist())
    if smoke:
        match_ids = match_ids[: args.matches]
    ids_by_match = {m: set(g["current_event_id"]) for m, g in manifest[manifest["match_id"].isin(match_ids)].groupby("match_id")}
    if not smoke:
        progress.update("feature_extraction", "running", "features", f"{len(match_ids)} Tier B matches, {args.workers} workers")
    t0 = time.perf_counter()
    frames, timings = [], {}
    with Pool(args.workers, initializer=_init, initargs=(canon.final_test, ids_by_match)) as pool:
        for k, (m, df, sec) in enumerate(pool.imap_unordered(_one, match_ids), 1):
            frames.append(df)
            timings[m] = sec
            if k % 20 == 0 or k == len(match_ids):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(match_ids)} matches, {time.perf_counter() - t0:.0f} s elapsed", flush=True)
    feats = pd.concat(frames, ignore_index=True)
    sub = manifest[manifest["match_id"].isin(match_ids)][["row_id", "match_id", "current_event_id"]]
    if feats["event_id"].duplicated().any():
        raise RuntimeError("an event was extracted twice")
    merged = sub.merge(feats.drop(columns="match_id"), left_on="current_event_id", right_on="event_id", how="left",
                       validate="one_to_one", indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        raise RuntimeError(f"{missing} canonical rows have no extracted features")
    merged = merged.drop(columns=["_merge", "event_id"]).sort_values("row_id").reset_index(drop=True)
    for c in merged.columns:
        if merged[c].dtype == object and c not in ("current_event_id", "orientation", "orientation_route", "actor_flag_team",
                                                   "actor_exclusion_route"):
            merged[c] = merged[c].astype(float)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp, index=False)
    tmp.replace(out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    info = {"file": str(out.relative_to(ROOT)), "sha256": sha, "n_rows": len(merged), "n_matches": len(match_ids),
            "workers": args.workers, "wall_seconds": round(time.perf_counter() - t0, 1),
            "per_match_seconds": {"mean": float(np.mean(list(timings.values()))), "max": float(np.max(list(timings.values())))},
            "smoke_test": smoke}
    print(json.dumps(info, indent=1))
    if not smoke:
        (OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "tables/feature_table_manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        progress.update("feature_extraction", "completed", "features", f"{len(merged)} rows, sha256 {sha[:12]}",
                        outputs=[info["file"], "results/spatial_features_experiment8_2026-12-08/tables/feature_table_manifest.json"])


if __name__ == "__main__":
    main()
