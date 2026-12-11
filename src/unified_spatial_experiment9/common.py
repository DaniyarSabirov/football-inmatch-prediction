"""Shared infrastructure of experiment 9: paths, canonical inputs, checkpoints, progress (with heartbeats).

Canonical rows / folds / history windows come from experiment 8's verified loader (which itself verifies the
unified benchmark manifest), and the spatial feature table is experiment 8's audited table, verified by
SHA-256 before use. Nothing here imports torch or xgboost (process isolation, runtime_incident_2026-12-08.md).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.sequence_models.splits import LeakageError, assert_no_final_test
from src.utils.paths import PROJECT_ROOT

from .registry import load_config

K = 15
CFG_PATH = PROJECT_ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml"
OUT_DIR = PROJECT_ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
ART_DIR = PROJECT_ROOT / "data/interim/unified_spatial_experiment9"
CKPT = ART_DIR / "checkpoints"
EXP8_CKPT = PROJECT_ROOT / "data/interim/spatial_features_experiment8/checkpoints"
FEATURE_TABLE = PROJECT_ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet"
FEATURE_TABLE_SHA256 = "d6224a9a11df6eed1dc24d19639f0b574e577e0c619ff04195a33dda3bf0e798"
STOP_SEED_BASE = 20261123          # 6B / 6C stopping-subset seed base: identical stopping matches per outer fold


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def config_sha256() -> str:
    return sha256_file(CFG_PATH)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ============================================================================ canonical inputs
_FEATURES_VERIFIED: dict[str, bool] = {}


def load_inputs(features: bool = True):
    """(canonical, feature table or None). Verifies the manifest (experiment-8 loader) and the table hash."""
    from src.spatial_experiment8.data import load_canonical, load_feature_table
    canon = load_canonical()
    assert_no_final_test(canon.manifest["match_id"].unique().tolist(), canon.final_test)
    feats = None
    if features:
        if not _FEATURES_VERIFIED.get("ok"):
            if sha256_file(FEATURE_TABLE) != FEATURE_TABLE_SHA256:
                raise LeakageError("experiment-8 spatial feature table hash differs from the registered hash")
            _FEATURES_VERIFIED["ok"] = True
        # memory: only the model columns (+ goalkeeper-sensitivity diagnostics + keys); same values, same
        # alignment check as experiment 8's load_feature_table (incident 2026-12-09 18:03, swapping)
        from src.spatial_experiment8.registry import FEATURE_NAMES, GOALKEEPER_SENSITIVITY_COLUMNS
        cols = ["row_id", "current_event_id", *FEATURE_NAMES, *GOALKEEPER_SENSITIVITY_COLUMNS]
        feats = pd.read_parquet(FEATURE_TABLE, columns=cols)
        if len(feats) != len(canon.manifest) or not np.array_equal(feats["row_id"].to_numpy(), canon.manifest["row_id"].to_numpy()) \
                or not np.array_equal(feats["current_event_id"].to_numpy(), canon.manifest["current_event_id"].to_numpy()):
            raise LeakageError("feature table rows are not aligned with the canonical manifest")
        num = [c for c in cols if c not in ("row_id", "current_event_id")]
        feats[num] = feats[num].astype(np.float64)
    return canon, feats


def stopping_matches(train_match_ids, fold_id: int, fraction: float = 0.10) -> tuple[list[int], list[int]]:
    """6B/6C rule: deterministic match-grouped (fit, stop) split of the outer-training matches."""
    ms = sorted(int(m) for m in train_match_ids)
    seed = int(np.random.SeedSequence([STOP_SEED_BASE, 7, int(fold_id), 0]).generate_state(1, dtype=np.uint32)[0])
    n_stop = max(1, int(round(fraction * len(ms))))
    stop = sorted(int(m) for m in np.random.default_rng(seed).choice(ms, n_stop, replace=False))
    s = set(stop)
    return [m for m in ms if m not in s], stop


def derive_seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, dtype=np.uint32)[0])


# ============================================================================ checkpoints
def ckpt_dir(arm: str, variant: str, config: str, fold: int, root: Path = CKPT) -> Path:
    return root / arm / variant / config.replace("+", "_") / f"fold{fold}"


LOCK_DIR = ART_DIR / "locks"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(task: str, root: Path | None = None) -> Path | None:
    """Atomically claim a (arm, variant, configuration, fold) task for this process (O_CREAT | O_EXCL lock file).

    Returns the lock path, or None if another LIVE process holds the claim. A lock whose owner process no longer
    exists (crash, kill) is stale and is taken over. Lets several workers of one family share a queue without ever
    training the same fold twice; the result of a fold does not depend on which worker computes it (seeds are
    derived from the task, not from the worker)."""
    d = root or LOCK_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / (task.replace("/", "_").replace("|", "__").replace("+", "_") + ".lock")
    for _ in range(3):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "claimed": now()}).encode())
            os.close(fd)
            return p
        except FileExistsError:
            try:
                owner = json.loads(p.read_text())["pid"]
            except Exception:                                      # noqa: BLE001  (half-written lock: retry)
                owner = None
            if owner is not None and _pid_alive(owner) and int(owner) != os.getpid():
                return None
            if owner is not None and int(owner) == os.getpid():
                return p
            try:
                p.unlink()                                         # stale: owner died
            except FileNotFoundError:
                pass
    return None


def release(lock: Path | None) -> None:
    if lock is not None:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def is_complete(d: Path, n_val: int | None = None, allow_zero: bool = True) -> bool:
    meta = d / "meta.json"
    if not meta.exists():
        return False
    try:
        m = json.loads(meta.read_text())
        if not m.get("complete"):
            return False
        p = np.load(d / "proba.npy")
        rid = np.load(d / "row_id.npy")
    except Exception:
        return False
    ok = p.ndim == 2 and p.shape[1] == K and len(rid) == len(p) and np.isfinite(p).all() and (p >= 0).all() \
        and np.abs(p.sum(1) - 1).max() < 1e-9 and hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() == m["proba_sha256"]
    if n_val is not None:
        ok = ok and len(p) == n_val
    return bool(ok)


def write_ckpt(d: Path, proba: np.ndarray, row_id: np.ndarray, meta: dict, extra: dict[str, bytes] | None = None,
               arrays: dict[str, np.ndarray] | None = None) -> None:
    """Atomic: everything is written to <d>.tmp and renamed; ``meta.complete`` is set last."""
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    proba = np.ascontiguousarray(proba, dtype=np.float64)
    np.save(tmp / "proba.npy", proba)
    np.save(tmp / "row_id.npy", np.asarray(row_id, dtype=np.int64))
    for name, arr in (arrays or {}).items():
        np.save(tmp / f"{name}.npy", arr)
    for name, blob in (extra or {}).items():
        (tmp / name).write_bytes(blob)
    meta = {**meta, "proba_sha256": hashlib.sha256(proba.tobytes()).hexdigest(), "complete": True}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def assemble(arm: str, variant: str, config: str, manifest: pd.DataFrame, root: Path = CKPT,
             arrays: tuple[str, ...] = ()) -> tuple[np.ndarray, list[dict], dict[str, np.ndarray]]:
    """Concatenate the 5 fold checkpoints into canonical row order and verify fold membership."""
    P = np.full((len(manifest), K), np.nan)
    extra = {a: None for a in arrays}
    metas = []
    pos = pd.Series(np.arange(len(manifest)), index=manifest["row_id"].to_numpy())
    fold = manifest["fold_id"].to_numpy()
    for k in range(5):
        d = ckpt_dir(arm, variant, config, k, root)
        if not is_complete(d, int((fold == k).sum())):
            raise ValueError(f"{d}: missing, incomplete or corrupted checkpoint")
        meta = json.loads((d / "meta.json").read_text())
        p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
        idx = pos.loc[rid].to_numpy()
        if not (fold[idx] == k).all():
            raise ValueError(f"{d}: rows are not exactly outer fold {k}")
        P[idx] = p
        for a in arrays:
            arr = np.load(d / f"{a}.npy")
            if extra[a] is None:
                extra[a] = np.full((len(manifest),) + arr.shape[1:], np.nan)
            extra[a][idx] = arr
        metas.append(meta)
    if np.isnan(P).any():
        raise ValueError(f"{arm}/{variant}/{config}: rows without prediction")
    return P, metas, extra


# ============================================================================ progress (with heartbeats)
JSON_PATH = OUT_DIR / "progress.json"
MD_PATH = OUT_DIR / "PROGRESS.md"
STATUSES = ("pending", "running", "completed", "verified", "failed", "reused", "not_applicable", "blocked", "skipped")


@contextmanager
def _locked():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ".progress.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _load() -> dict:
    if JSON_PATH.exists():
        return json.loads(JSON_PATH.read_text(encoding="utf-8"))
    return {"title": "Experiment 9 - unified spatial benchmark (actions15_360current_v1)", "tasks": {}, "events": [],
            "continuation": "see CONTINUATION.md"}


def _write(state: dict) -> None:
    tmp = JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, default=_json_default), encoding="utf-8")
    os.replace(tmp, JSON_PATH)
    tasks = state["tasks"]
    counts = {s: sum(1 for v in tasks.values() if v["status"] == s) for s in STATUSES}
    lines = ["# Progress - experiment 9 (unified spatial benchmark)", "",
             f"Last update: {now()}. Generated from `progress.json` (do not edit by hand). Continuation: `CONTINUATION.md`.", "",
             "Status counts: " + ", ".join(f"{s} {c}" for s, c in counts.items() if c), ""]
    for status in ("running", "failed", "blocked", "pending", "completed", "verified", "reused", "not_applicable", "skipped"):
        items = [(k, v) for k, v in tasks.items() if v["status"] == status]
        if not items:
            continue
        lines += [f"## {status} ({len(items)})", ""]
        if status in ("completed", "verified", "reused", "not_applicable") and len(items) > 40:
            lines += [f"{len(items)} tasks (listed in progress.json).", ""]
            continue
        lines += ["| Task | Phase | PID | Started | Heartbeat | Finished | Note |", "|---|---|---|---|---|---|---|"]
        for k, v in items:
            note = str(v.get("note", "")).replace("|", "/").replace("\n", " ")[:200]
            lines.append(f"| {k} | {v.get('phase', '')} | {v.get('pid', '')} | {v.get('started', '')} | "
                         f"{v.get('heartbeat', '')} | {v.get('finished', '')} | {note} |")
        lines.append("")
    lines += ["## Event log (latest 80)", ""] + [f"- {e['time']} - {e['task']}: {e['status']} {e.get('note', '')}"
                                                 for e in state["events"][-80:]]
    tmp = MD_PATH.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, MD_PATH)


def update(task: str, status: str, phase: str = "", note: str = "", outputs: list[str] | None = None,
           log_event: bool = True, **extra) -> None:
    if status not in STATUSES:
        raise ValueError(status)
    with _locked():
        state = _load()
        rec = state["tasks"].setdefault(task, {"status": "pending", "phase": phase})
        if phase:
            rec["phase"] = phase
        if status == "running" and rec["status"] != "running":
            rec["started"] = now()
            rec.pop("finished", None)
        if status == "running":
            rec["heartbeat"] = now()
        if status in ("completed", "verified", "failed", "blocked", "skipped", "reused", "not_applicable"):
            rec["finished"] = now()
        rec["status"] = status
        if note:
            rec["note"] = note
        if outputs is not None:
            rec["outputs"] = outputs
        rec.update(extra)
        if log_event:
            state["events"].append({"time": now(), "task": task, "status": status, "note": note[:240]})
        _write(state)


def heartbeat(task: str, note: str) -> None:
    update(task, "running", note=note, log_event=False, pid=os.getpid())


def register(tasks: list[tuple[str, str, dict]]) -> None:
    with _locked():
        state = _load()
        for task, phase, extra in tasks:
            rec = state["tasks"].setdefault(task, {"status": "pending", "phase": phase})
            for k, v in extra.items():
                rec.setdefault(k, v)
        _write(state)


def task_status(task: str) -> str | None:
    st = _load()
    return st["tasks"].get(task, {}).get("status")


__all__ = ["K", "OUT_DIR", "ART_DIR", "CKPT", "EXP8_CKPT", "load_inputs", "load_config", "stopping_matches",
           "derive_seed", "ckpt_dir", "is_complete", "write_ckpt", "assemble", "update", "heartbeat", "register",
           "config_sha256", "sha256_file", "now"]
