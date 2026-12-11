"""Persistent progress tracking for the unified benchmark audit.

``progress.json`` holds one record per task (status, timestamps, outputs, notes);
``PROGRESS.md`` is regenerated from it on every update. Writes are atomic (temp file + rename)
and guarded by an advisory lock, so concurrent workers never corrupt the files.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.utils.paths import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "results" / "unified_benchmark_audit_2026-12-07"
JSON_PATH = OUT_DIR / "progress.json"
MD_PATH = OUT_DIR / "PROGRESS.md"
STATUSES = ("pending", "running", "completed", "failed", "blocked", "skipped")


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


def _load() -> dict:
    if JSON_PATH.exists():
        return json.loads(JSON_PATH.read_text(encoding="utf-8"))
    return {"title": "Unified benchmark audit 2026-12-07", "tasks": {}, "events": []}


def _write(state: dict) -> None:
    tmp = JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, JSON_PATH)
    lines = [f"# Progress — unified benchmark audit", "",
             f"Last update: {now()}. Generated from `progress.json` (do not edit by hand).", ""]
    for status in ("running", "failed", "blocked", "pending", "completed", "skipped"):
        items = [(k, v) for k, v in state["tasks"].items() if v["status"] == status]
        if not items:
            continue
        lines += [f"## {status.capitalize()} ({len(items)})", "", "| Task | Phase | Started | Finished | Outputs | Notes |",
                  "|---|---|---|---|---|---|"]
        for k, v in items:
            outs = "<br>".join(f"`{o}`" for o in v.get("outputs", []))
            note = str(v.get("note", "")).replace("|", "/").replace("\n", " ")
            lines.append(f"| {k} | {v.get('phase', '')} | {v.get('started', '')} | {v.get('finished', '')} | {outs} | {note} |")
        lines.append("")
    lines += ["## Event log (latest 40)", ""] + [f"- {e['time']} — {e['task']}: {e['status']} {e.get('note', '')}"
                                                 for e in state["events"][-40:]]
    tmp = MD_PATH.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, MD_PATH)


def update(task: str, status: str, phase: str = "", note: str = "", outputs: list[str] | None = None) -> None:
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
        if status in ("completed", "failed", "blocked", "skipped"):
            rec["finished"] = now()
        rec["status"] = status
        if note:
            rec["note"] = note
        if outputs is not None:
            rec["outputs"] = outputs
        state["events"].append({"time": now(), "task": task, "status": status, "note": note[:200]})
        _write(state)


def register(tasks: list[tuple[str, str]]) -> None:
    """Register (task, phase) pairs as pending unless they already exist."""
    with _locked():
        state = _load()
        for task, phase in tasks:
            state["tasks"].setdefault(task, {"status": "pending", "phase": phase})
        _write(state)


if __name__ == "__main__":  # python -m src.unified_benchmark.progress TASK STATUS [NOTE]
    import sys
    update(sys.argv[1], sys.argv[2], note=" ".join(sys.argv[3:]))
