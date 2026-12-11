"""Experiment-9 supervisor (performance amendment 2026-12-09): monitoring, failure recovery, adaptive concurrency.

Every 60 s:
  1. memory: swap-ins over 10 s (vm_stat), swap usage, RSS of every experiment worker -> logs/supervisor.out
     and performance/supervisor_samples.csv;
  2. failure recovery: every queue line "queue <name>: exit <code> (<args>)" with code != 0 is re-launched once more
     (up to 3 times per invocation) as queue "<name>_retry<k>"; workers resume from verified checkpoints / epoch
     checkpoints and fold claims prevent duplicates. A worker without log progress for 120 min is reported;
  3. adaptive concurrency: if swap-ins exceed 25,000 / 10 s in 3 consecutive samples, the most recently started
     PAUSABLE worker (pool members launched by the supervisor) is paused with SIGSTOP (lossless; it keeps its claim);
     after 5 consecutive calm samples (< 4,000 / 10 s) paused workers are resumed with SIGCONT;
  4. deferred launches: a command is started once its trigger pid has exited (e.g. RF once XGB has finished);
     MLR worker 8917 (paused 18:03) is resumed if still stopped 5 min after the XGB queue has exited (backup for slot A).
Usage: nohup python scripts/unified_spatial_experiment9/supervisor.py &   (stops when no experiment worker, queue or
deferred launch remains)
"""

from __future__ import annotations

import csv
import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
LOGS = RES / "logs"
PERF = RES / "performance"
STATE = PERF / "supervisor_state.json"
Q = "scripts/unified_spatial_experiment9/run_queue.sh"
POOL = "scripts/unified_spatial_experiment9/run_pool.sh"

MLR_ARGS = ("--family MLR --configs H2+S-GEO+S-VIS H1+S-GEO+S-VIS S-GEO+S-VIS S-ACTOR S-LOCAL S-DIRECTIONAL S-SHAPE "
            "S-VIS H2+S-ACTOR H2+S-LOCAL H2+S-DIRECTIONAL H2+S-SHAPE H2+S-VIS H5+S-ACTOR H5+S-LOCAL H5+S-DIRECTIONAL "
            "H5+S-SHAPE")
RF_ARGS = ["--family RF", "--family RF --arm exploratory", "--family RF --arm rf_lambda_inner_cv --configs H5 H5+S-GEO"]
DEFERRED = [
    {"name": "rf_pool", "trigger_pid": 8896, "env": {"E9_RF_NJOBS": "3"},
     "cmd": ["sh", POOL, "rf", "1", *RF_ARGS]},
    # amendment 23:40: MLR is the critical path (77 folds x ~550 s). The paused worker 8917 predates the fold
    # locks, so it is replaced (SIGKILL; only its unfinished fold is lost) by a 2-member lock-aware pool with the
    # SAME BLAS thread count (VECLIB_MAXIMUM_THREADS=2 -> identical arithmetic to the 8 finished MLR folds).
    {"name": "mlr_pool", "trigger_pid": 8896, "kill_first": [8917], "ignore_exit_args": MLR_ARGS,
     "env": {"VECLIB_MAXIMUM_THREADS": "2"}, "cmd": ["sh", POOL, "mlr", "2", MLR_ARGS]},
    # second RF lane once slot C (HNB + MLP queue) has finished and its memory is free
    {"name": "rf_pool2", "trigger_pid": 11587, "env": {"E9_RF_NJOBS": "3"},
     "cmd": ["sh", Q, "rf_lane2", *RF_ARGS]},
]
MLR_PAUSED_PID, XGB_QUEUE_PID = 8917, 8896


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with open(LOGS / "supervisor.out", "a") as fh:
        fh.write(line + "\n")


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def proc_state(pid):
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def workers():
    r = subprocess.run(["ps", "-axo", "pid=,lstart=,rss=,stat=,command="], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        if "run_worker.py" in line and "grep" not in line:
            parts = line.split()
            pid, rss, stat = int(parts[0]), int(parts[6]), parts[7]
            out.append({"pid": pid, "rss_mb": rss // 1024, "stat": stat, "cmd": " ".join(parts[8:])[:200],
                        "start": " ".join(parts[1:6])})
    return out


def swapins_10s():
    r = subprocess.run(["vm_stat", "-c", "2", "10"], capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1].split()
    return int(last[-2])


def swap_used_mb():
    r = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", r)
    return float(m.group(1)) if m else float("nan")


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"handled_exits": [], "retries": {}, "paused": [], "launched": [], "mlr_resume_at": None}


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE)


def launch(cmd, env_extra, name):
    env = {**os.environ, **env_extra}
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    log(f"LAUNCH {name}: pid {p.pid}: {' '.join(cmd)} env {env_extra}")
    return p.pid


def scan_failures(st):
    for f in sorted(LOGS.glob("queue_*.out")):
        for line in f.read_text(errors="ignore").splitlines():
            m = re.match(r"(\S+ \S+) queue (\S+): exit (\d+) \((.*)\)$", line)
            if not m:
                continue
            key = f"{f.name}|{m.group(1)}|{m.group(4)}"
            if key in st["handled_exits"]:
                continue
            st["handled_exits"].append(key)
            code, args = int(m.group(3)), m.group(4)
            if code == 0:
                continue
            if f.name == "queue_mlr.out" and any(args == d.get("ignore_exit_args") for d in DEFERRED):
                log(f"exit {code} of replaced MLR queue ignored (superseded by mlr_pool)")
                continue
            n = st["retries"].get(args, 0)
            if n >= 3:
                log(f"FAILURE (no more retries) {m.group(2)} exit {code}: {args}")
                continue
            st["retries"][args] = n + 1
            env = {"E9_TORCH_THREADS": "1"} if ("LSTM" in args or "MLP" in args) else {}
            log(f"FAILURE {m.group(2)} exit {code}: {args} -> retry {n + 1}")
            launch(["sh", Q, f"{m.group(2)}_retry{n + 1}", args], env, f"retry {args}")


def stalled():
    now = time.time()
    for f in LOGS.glob("worker_*_2*.log"):
        age = now - f.stat().st_mtime
        if 7200 < age < 7200 + 70 and not f.read_text(errors="ignore").rstrip().endswith("worker finished"):
            log(f"WARNING no progress for 120 min in {f.name}")


def main():
    PERF.mkdir(parents=True, exist_ok=True)
    st = load_state()
    log(f"supervisor start pid {os.getpid()}")
    hot, calm = 0, 0
    samples = PERF / "supervisor_samples.csv"
    new = not samples.exists()
    with open(samples, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "swapins_10s", "swap_used_mb", "n_workers", "n_paused", "workers_rss_mb"])
        while True:
            si = swapins_10s()
            ws = workers()
            w.writerow([f"{datetime.now():%F %T}", si, swap_used_mb(), len(ws), sum("T" in x["stat"] for x in ws),
                        ";".join(f"{x['pid']}:{x['rss_mb']}" for x in ws)])
            fh.flush()
            scan_failures(st)
            stalled()
            # deferred launches
            for d in DEFERRED:
                if d["name"] not in st["launched"] and not alive(d["trigger_pid"]):
                    for kp in d.get("kill_first", []):
                        if alive(kp):
                            os.kill(kp, signal.SIGKILL)
                            log(f"KILL superseded worker {kp} before {d['name']}")
                            time.sleep(5)
                    launch(d["cmd"], d["env"], d["name"])
                    st["launched"].append(d["name"])
            # backup: resume MLR after the XGB queue has exited
            if not alive(XGB_QUEUE_PID) and alive(MLR_PAUSED_PID) and "T" in proc_state(MLR_PAUSED_PID):
                if st["mlr_resume_at"] is None:
                    st["mlr_resume_at"] = time.time() + 300
                elif time.time() > st["mlr_resume_at"]:
                    os.kill(MLR_PAUSED_PID, signal.SIGCONT)
                    log(f"RESUME MLR worker {MLR_PAUSED_PID} (backup for slot A)")
            # adaptive concurrency
            hot = hot + 1 if si > 25000 else 0
            calm = calm + 1 if si < 4000 else 0
            if hot >= 3:
                running = [x for x in ws if "T" not in x["stat"]]
                if len(running) > 2:                  # never below two running workers
                    x = max(running, key=lambda x: datetime.strptime(x["start"], "%a %b %d %H:%M:%S %Y"))
                    os.kill(x["pid"], signal.SIGSTOP)
                    st["paused"].append(x["pid"])
                    log(f"PAUSE worker {x['pid']} ({x['cmd'][:90]}) - swap-ins {si}/10s in 3 samples")
                hot = 0
            if calm >= 5 and st["paused"]:
                pid = st["paused"].pop()
                if alive(pid):
                    os.kill(pid, signal.SIGCONT)
                    log(f"RESUME worker {pid} (calm)")
                calm = 0
            save_state(st)
            busy = ws or any(d["name"] not in st["launched"] for d in DEFERRED) or \
                subprocess.run(["pgrep", "-f", "run_queue.sh|run_schedule"], capture_output=True).returncode == 0
            if not busy:
                log("no worker, queue or deferred launch left: supervisor exits")
                return
            time.sleep(50)


if __name__ == "__main__":
    main()
