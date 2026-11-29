"""Supervisor for experiment 7 (RF-H5): runs the experiment and its independent audit as one
lifecycle, independently of any interactive session (architecture of the 6B / 6C supervisors).

- ``--detach`` re-launches the supervisor in a NEW SESSION (no controlling terminal, immune to
  SIGHUP when the launching terminal / tool session ends; stdin from /dev/null) and returns.
- A non-blocking ``fcntl`` lock (released by the kernel if the process dies) prevents a second
  supervisor; the runner holds its own lock as well.
- ``caffeinate -d -i -w <supervisor pid>`` prevents idle DISPLAY sleep and idle SYSTEM sleep for
  exactly the supervisor's lifetime (training, evaluation and audit) and exits with it. The
  ``pmset -g assertions`` entries owned by that caffeinate process are recorded after start and
  re-checked after it has exited. No power, screensaver, lock-screen or security setting is changed.
- Stages: runner (full or ``--smoke``), then the independent verifier (full mode only). Exit
  codes, PIDs, timestamps and log paths are written atomically to ``run_status.json``;
  ``COMPLETED`` is written only if every stage exited 0.
- Workers. Experiment 7 has NO worker processes: forests are fitted sequentially inside the
  runner, with scikit-learn's thread pool inside one fit. An exception in a tree-building thread
  propagates to the runner, which then exits non-zero; an out-of-memory or other kill hits the
  runner process itself. (Experiment 6C finding F3 - a killed worker was not restarted - therefore
  cannot occur.)
- Recovery: if the runner is killed by a signal (negative exit code), it is restarted at most
  ``MAX_RESTARTS`` times and resumes from its atomic completed-fit checkpoints (incompatible or
  corrupted checkpoints are refused). Ordinary failures (positive exit codes, e.g. failed
  integrity checks or exceptions) are never retried and never produce ``COMPLETED``.

- ``--audit-only``: re-runs ONLY the independent audit stage (e.g. after a correction of the audit
  code), never the experiment. It refuses unless the previous full run's experiment stage exited 0
  and its result directory exists; it writes ``run_status_audit_rerun.json`` and leaves the original
  ``run_status.json`` unchanged. ``COMPLETED`` is written only if the re-run audit exits 0.

Inspect a run with ``--status`` (never starts anything).

Usage:
    .venv/bin/python scripts/supervise_random_forest_h5_experiment7.py --detach            # full experiment + audit
    .venv/bin/python scripts/supervise_random_forest_h5_experiment7.py --detach --smoke    # lifecycle test (smoke only)
    .venv/bin/python scripts/supervise_random_forest_h5_experiment7.py --status
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ART = PROJECT_ROOT / "data" / "interim" / "random_forest_h5_experiment7"
MAX_RESTARTS = 2


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def write_status(path: Path, status: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(status, indent=1))
    os.replace(tmp, path)


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def assertions_of(pid: int) -> list[str]:
    """Names of the ``pmset -g assertions`` entries owned by process ``pid``."""
    try:
        out = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"pmset unavailable: {exc.__class__.__name__}"]
    names = []
    for line in out.splitlines():
        if f"pid {pid}(" in line:
            for name in ("PreventUserIdleDisplaySleep", "PreventUserIdleSystemSleep", "PreventSystemSleep", "PreventDiskIdle"):
                if f"] {name}" in line or f" {name} " in line:
                    names.append(name)
    return sorted(set(names))


def run_stages(stages: list[tuple[str, list[str], Path]], status: dict, status_path: Path, max_restarts: int = MAX_RESTARTS,
               cwd: Path = PROJECT_ROOT) -> bool:
    """Run the stages in order; restart only the first ('experiment') stage after a signal kill.
    Returns True iff every stage exited 0. Log handles are closed by ``with`` in every case."""
    for idx, (name, cmd, logp) in enumerate(stages):
        attempt = 0
        while True:
            with open(logp, "a") as lf:
                child = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
                st = {"stage": name, "attempt": attempt, "command": " ".join(cmd[1:]), "pid": child.pid,
                      "log": str(logp), "started": now(), "exit_code": None}
                status["stages"].append(st)
                status["current_pid"] = child.pid
                status["audit_pid" if name == "independent_audit" else "experiment_pid"] = child.pid
                write_status(status_path, status)
                code = child.wait()
            st["exit_code"], st["ended"] = code, now()
            status["current_pid"] = None
            write_status(status_path, status)
            print(f"{now()} stage {name} (attempt {attempt}) exited with {code}", flush=True)
            if code < 0 and name == "experiment" and attempt < max_restarts:
                attempt += 1
                print(f"{now()} killed by signal {-code}: restarting from completed-fit checkpoints", flush=True)
                continue
            break
        if code != 0:
            return False
    return True


def show_status(tag: str) -> int:
    p = ART / f"run_status{tag}.json"
    if not p.exists():
        print("no run status file")
        return 1
    s = json.loads(p.read_text())
    s["supervisor_alive"] = alive(s.get("supervisor_pid"))
    s["caffeinate_alive"] = alive(s.get("caffeinate_pid"))
    s["current_stage_alive"] = alive(s.get("current_pid"))
    s["completed_marker"] = (ART / f"COMPLETED{tag}").exists()
    if s["caffeinate_alive"]:
        s["caffeinate_assertions_now"] = assertions_of(s["caffeinate_pid"])
    ck = ART / "checkpoints"
    if not tag and ck.exists():
        s["completed_fits"] = len(list(ck.rglob("*.done.npz")))
        s["completed_fits_by_fold"] = {d.name: len(list(d.glob("*.done.npz"))) for d in sorted(ck.glob("fold*"))}
        s["folds_with_summary"] = sorted(d.name for d in ck.glob("fold*") if (d / "fold_summary.json").exists())
    print(json.dumps(s, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    a = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if a.smoke else "_audit_rerun" if a.audit_only else ""
    if a.status:
        return show_status(tag)
    if a.detach:
        with open(ART / f"supervisor{tag}.log", "a") as log:
            p = subprocess.Popen([PY, str(Path(__file__).resolve())] + (["--smoke"] if a.smoke else [])
                                 + (["--audit-only"] if a.audit_only else []), cwd=PROJECT_ROOT,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                 close_fds=True)
        print(f"supervisor started: pid {p.pid} (new session); status: {ART / f'run_status{tag}.json'}")
        return 0

    lock = open(ART / f"supervisor{tag}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{now()} another experiment-7 supervisor is running; refusing to start a duplicate", flush=True)
        lock.close()
        return 3
    status_path = ART / f"run_status{tag}.json"
    marker = ART / ("COMPLETED" if a.audit_only else f"COMPLETED{tag}")
    if a.audit_only:
        prev = json.loads((ART / "run_status.json").read_text()) if (ART / "run_status.json").exists() else {}
        exp = [x for x in prev.get("stages", []) if x["stage"] == "experiment"]
        import yaml
        out = PROJECT_ROOT / yaml.safe_load((PROJECT_ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())["output_dir"]
        if not exp or exp[-1]["exit_code"] != 0 or not out.exists():
            print(f"{now()} audit-only refused: no completed experiment stage / result directory", flush=True)
            lock.close()
            return 5
    if marker.exists() and not a.smoke:
        print(f"{now()} {marker} exists: experiment already complete; nothing started", flush=True)
        lock.close()
        return 4
    marker.unlink(missing_ok=True)
    caf = subprocess.Popen(["caffeinate", "-d", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    status = {"run_id": f"exp7-{dt.datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}", "mode": "smoke" if a.smoke else "full",
              "state": "running", "supervisor_pid": os.getpid(), "session_id": os.getsid(0), "caffeinate_pid": caf.pid,
              "caffeinate_command": f"caffeinate -d -i -w {os.getpid()}", "caffeinate_assertions_at_start": assertions_of(caf.pid),
              "workers": "none: sequential fits inside the experiment process; scikit-learn threads within one fit",
              "started": now(), "stages": [], "current_pid": None, "experiment_pid": None, "audit_pid": None}
    write_status(status_path, status)
    print(f"{now()} supervisor {os.getpid()} (session {os.getsid(0)}), caffeinate {caf.pid} "
          f"{status['caffeinate_assertions_at_start']}, run {status['run_id']}", flush=True)

    def on_term(signum, _frame):     # record an external termination; the stage child is terminated too
        status["state"] = f"terminated (signal {signum})"
        status["ended"] = now()
        if status.get("current_pid") and alive(status["current_pid"]):
            os.kill(status["current_pid"], signal.SIGTERM)
        write_status(status_path, status)
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    stages = [("experiment", [PY, "scripts/run_random_forest_h5_experiment7.py"] + (["--smoke"] if a.smoke else []), ART / f"run{tag}.log")]
    if a.audit_only:
        stages = [("independent_audit", [PY, "scripts/verify_random_forest_h5_experiment7.py"], ART / "verify_audit_rerun.log")]
        status["previous_run_status"] = "run_status.json (unchanged)"
    elif not a.smoke:
        stages.append(("independent_audit", [PY, "scripts/verify_random_forest_h5_experiment7.py"], ART / "verify.log"))
    ok = run_stages(stages, status, status_path)
    status["state"] = "completed" if ok else "failed"
    status["experiment_exit_code"] = next((s["exit_code"] for s in reversed(status["stages"]) if s["stage"] == "experiment"), None)
    status["audit_exit_code"] = next((s["exit_code"] for s in reversed(status["stages"]) if s["stage"] == "independent_audit"), None)
    status["caffeinate_assertions_before_exit"] = assertions_of(caf.pid)
    status["ended"] = now()
    write_status(status_path, status)
    if ok:
        marker.write_text(json.dumps({"run_id": status["run_id"], "completed": status["ended"],
                                      "exit_codes": {s["stage"]: s["exit_code"] for s in status["stages"]}}, indent=1))
    caf.terminate()          # also exits on its own when this process exits (-w)
    caf.wait(timeout=10)
    status["caffeinate_exit_code"] = caf.returncode
    status["caffeinate_assertions_after_exit"] = assertions_of(caf.pid)
    write_status(status_path, status)
    print(f"{now()} supervisor finished: {status['state']}", flush=True)
    lock.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
