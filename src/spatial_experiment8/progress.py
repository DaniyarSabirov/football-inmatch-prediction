"""Persistent progress tracking for experiment 8 (same design as the unified benchmark's
``progress`` module, with this experiment's output directory).

``progress.json`` holds one record per task (status, timestamps, outputs, notes) and an event log;
``PROGRESS.md`` is regenerated from it on every update. Writes are atomic (temp file + rename) and
guarded by an advisory lock, so concurrent workers never corrupt the files.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone

from .data import OUT_DIR

JSON_PATH = OUT_DIR / "progress.json"
MD_PATH = OUT_DIR / "PROGRESS.md"
STATUSES = ("pending", "running", "completed", "failed", "blocked", "skipped")
CONTINUATION = ("caffeinate -dims & ; .venv/bin/python -u scripts/spatial_experiment8/run_training.py --resume "
                "(skips every completed (config, fold) checkpoint); see CONTINUATION.md")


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
    return {"title": "Experiment 8 - spatial features (actions15_360current_v1)", "tasks": {}, "events": [],
            "continuation_command": CONTINUATION}


def _write(state: dict) -> None:
    tmp = JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, JSON_PATH)
    lines = ["# Progress - experiment 8 (spatial features)", "",
             f"Last update: {now()}. Generated from `progress.json` (do not edit by hand).", "",
             f"Continuation: `{state.get('continuation_command', CONTINUATION)}`", ""]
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
    lines += ["## Event log (latest 60)", ""] + [f"- {e['time']} - {e['task']}: {e['status']} {e.get('note', '')}"
                                                 for e in state["events"][-60:]]
    tmp = MD_PATH.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, MD_PATH)


def update(task: str, status: str, phase: str = "", note: str = "", outputs: list[str] | None = None, **extra) -> None:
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
        rec.update(extra)
        state["events"].append({"time": now(), "task": task, "status": status, "note": note[:240]})
        _write(state)


def register(tasks: list[tuple[str, str]]) -> None:
    with _locked():
        state = _load()
        for task, phase in tasks:
            state["tasks"].setdefault(task, {"status": "pending", "phase": phase})
        _write(state)


if __name__ == "__main__":  # python -m src.spatial_experiment8.progress TASK STATUS [NOTE]
    import sys
    update(sys.argv[1], sys.argv[2], note=" ".join(sys.argv[3:]))
