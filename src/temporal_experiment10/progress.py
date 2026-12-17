"""Progress file of experiment 10 (results/temporal_features_experiment10_2026-12-15/progress.json), file-locked."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone

from .data import OUT_DIR

PATH = OUT_DIR / "progress.json"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@contextmanager
def _locked():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ".progress.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def update(task: str, status: str, note: str = "", **extra) -> None:
    with _locked():
        st = json.loads(PATH.read_text()) if PATH.exists() else {"tasks": {}, "events": []}
        rec = st["tasks"].setdefault(task, {})
        if status == "running":
            rec["started"] = now()
        else:
            rec["finished"] = now()
        rec.update({"status": status, "note": note, **extra})
        st["events"].append({"time": now(), "task": task, "status": status, "note": note[:240]})
        tmp = PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=1, default=str))
        os.replace(tmp, PATH)
