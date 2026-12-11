"""Detached supervisor for the long training jobs (MLP / LSTM / RF on H1 and H2).

- Runs a queue of (family, feature, fold) jobs with at most N single-thread worker processes.
- A job whose fold result exists is skipped; interrupted jobs resume from fit/epoch checkpoints.
- Every 30 s writes ``training_status.json`` (running jobs, elapsed time, last log line, memory)
  and updates ``progress.json`` / ``PROGRESS.md``.
- A failed job is retried once (resuming from its checkpoints); a second failure is recorded
  as FAILED with the traceback location and the queue continues.

python scripts/unified_benchmark/supervise_training.py --detach      # start in the background
python scripts/unified_benchmark/supervise_training.py --status      # print the status file
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import ART_DIR  # noqa: E402
from src.unified_benchmark.trainers import fold_done  # noqa: E402

LOG_DIR = ART_DIR / "logs"
STATUS = ART_DIR / "training_status.json"
LOCK = ART_DIR / "supervisor.lock"
PY = str(ROOT / ".venv/bin/python")
TASK = {"MLP": "E4 MLP H1/H2", "LSTM": "E5 LSTM H1/H2", "RF": "E6 RF H1/H2"}
# longest jobs first
JOBS = [(fam, feat, k) for fam, feat in (("LSTM", "H2"), ("LSTM", "H1"), ("MLP", "H2"), ("MLP", "H1"), ("RF", "H2"), ("RF", "H1"))
        for k in range(5)]


def last_line(path: Path) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 2000))
            lines = fh.read().decode(errors="replace").strip().splitlines()
            return lines[-1] if lines else ""
    except FileNotFoundError:
        return ""


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) / 1024 if out else float("nan")


def supervise(max_workers: int) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another supervisor is running")
        return
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "UB_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    queue = [j for j in JOBS if not fold_done(ART_DIR, *j)]
    attempts: dict[tuple, int] = {}
    running: dict[tuple, tuple[subprocess.Popen, float, Path]] = {}
    failed: list[dict] = []
    for fam in TASK:
        if any(j[0] == fam for j in queue):
            P.update(TASK[fam], "running", note=f"supervisor pid {os.getpid()} started; queue {sum(j[0] == fam for j in queue)} folds")
    t_start = time.time()
    while queue or running:
        while queue and len(running) < max_workers:
            job = queue.pop(0)
            attempts[job] = attempts.get(job, 0) + 1
            log = LOG_DIR / f"{job[0]}_{job[1]}_fold{job[2]}.log"
            fh = open(log, "a")
            fh.write(f"===== attempt {attempts[job]} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            fh.flush()
            p = subprocess.Popen([PY, "-u", str(ROOT / "scripts/unified_benchmark/train_worker.py"), *map(str, job)],
                                 stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            running[job] = (p, time.time(), log)
        time.sleep(30)
        for job, (p, t0, log) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[job]
            if rc == 0 and fold_done(ART_DIR, *job):
                continue
            if attempts[job] < 2:
                queue.insert(0, job)
            else:
                failed.append({"job": job, "returncode": rc, "log": str(log), "last": last_line(log)})
                P.update(TASK[job[0]], "failed", note=f"{job} failed twice (rc {rc}); see {log}")
        status = {"updated": P.now(), "supervisor_pid": os.getpid(), "elapsed_s": round(time.time() - t_start),
                  "running": [{"job": f"{j[0]}-{j[1]} fold {j[2]}", "pid": p.pid, "elapsed_s": round(time.time() - t0),
                               "rss_mb": round(rss_mb(p.pid), 1), "last_log": last_line(log)[-220:]}
                              for j, (p, t0, log) in running.items()],
                  "queued": [f"{j[0]}-{j[1]} fold {j[2]}" for j in queue],
                  "completed": [f"{j[0]}-{j[1]} fold {j[2]}" for j in JOBS if fold_done(ART_DIR, *j)],
                  "failed": failed}
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, STATUS)
        for fam, task in TASK.items():
            done = sum(fold_done(ART_DIR, f, ft, k) for f, ft, k in JOBS if f == fam)
            run = [s["job"] for s in status["running"] if s["job"].startswith(fam + "-")]
            if any(f["job"][0] == fam for f in failed):
                continue
            if done == 10:
                P.update(task, "completed", note="10/10 folds complete",
                         outputs=[f"data/interim/unified_benchmark_audit/training/{fam}_H1", f"data/interim/unified_benchmark_audit/training/{fam}_H2"])
            elif run:
                P.update(task, "running", note=f"{done}/10 folds complete; running: {', '.join(run)}")
    P.update("supervisor", "completed" if not failed else "failed", phase="E", note=f"all jobs finished; failed {len(failed)}")


def main() -> None:
    if "--status" in sys.argv:
        print(STATUS.read_text() if STATUS.exists() else "no status")
        return
    n = int(os.environ.get("UB_WORKERS", "5"))
    if "--detach" in sys.argv:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = open(LOG_DIR / "supervisor.log", "a")
        p = subprocess.Popen([PY, "-u", __file__], stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
        print(f"supervisor started, pid {p.pid}")
        return
    supervise(n)


if __name__ == "__main__":
    main()
