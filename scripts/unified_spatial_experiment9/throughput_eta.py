"""Measured throughput and completion estimate of experiment 9 (read-only).

For every arm / family: registered fold tasks, completed folds (verified checkpoints), remaining folds, measured
fold durations (median of the most recent completions, and by torch-thread setting), completions in the last
hour, and a lane-based ETA (lanes = concurrently running worker processes per family, taken from the live
process table; families that run one after another in the same slot are added up).
Writes results/.../performance/throughput_<timestamp>.json and appends a line to performance/eta_history.csv.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402
from src.unified_spatial_experiment9 import sources as SRC  # noqa: E402

PERF = C.OUT_DIR / "performance"
REP = {"XGB": "XGB", "MLR": "MLR", "MLP": "MLP", "RF": "RF-mix", "HNB": "HNB-gauss-T", "SMARKOV": "SMARKOV", "HMM": "HMM"}
FAM = {"XGB": "XGB", "MLR": "MLR", "MLP": "MLP", "LSTM": "LSTM", "FusionHead": "LSTM", "RF-orig": "RF", "RF-mix": "RF",
       "HNB-hist": "HNB", "HNB-gauss": "HNB", "HNB-hist-T": "HNB", "HNB-gauss-T": "HNB", "SMARKOV": "SMARKOV", "HMM": "HMM"}
LOGO = list(R.logo_configurations("H5+S-GEO+S-VIS"))
# RF prior estimate before any RF fold exists: 200 trees x ~1.5 s / tree (smoke) / 3 jobs + OOB / prediction
PRIOR = {"RF": 600.0}
RF_LAMBDA_FACTOR = 3.5          # 4 inner forests on 3/4 of the training rows, no outer forest


def tasks():
    t = []                                                   # (arm, family, ckpt variant dir, config, fold, weight)
    for c in R.coverage_cells():
        v, cfg = c["variant"], c["feature_configuration"]
        if not c["applicable"] or v not in FAM or SRC.source_of(v, cfg) != "exp9":
            continue
        fam = FAM[v]
        if fam == "LSTM":
            rep = v
        else:
            rep = REP[fam]
            if v != rep:
                continue
        for k in range(5):
            t.append(("primary", fam, rep, cfg, k, 1.0))
    for fam in ("MLP", "LSTM"):
        for cand in (0, 2):
            for cfg in ("H5", "H5+S-GEO"):
                t += [("tuning_sensitivity", fam, f"{fam}__cand{cand}", cfg, k, 1.0) for k in range(5)]
        for r in (1, 2):
            for cfg in ("H5", "H5+S-GEO"):
                t += [("seed_sensitivity", fam, f"{fam}__seed{r}", cfg, k, 1.0) for k in range(5)]
        for cfg in LOGO:
            t += [("exploratory", fam, fam, cfg, k, 1.0) for k in range(5)]
    for fam in ("MLP", "RF", "HNB"):
        for cfg in LOGO + ["H1+S-LOCAL-exclGK"]:
            if fam == "MLP" and cfg in LOGO:
                continue                                      # already added above
            t += [("exploratory", fam, REP[fam], cfg, k, 1.0) for k in range(5)]
    for cfg in ("H5", "H5+S-GEO"):
        t += [("rf_lambda_inner_cv", "RF", "RF-mix", cfg, k, RF_LAMBDA_FACTOR) for k in range(5)]
    return t


def live_lanes():
    r = subprocess.run(["ps", "-axo", "stat=,command="], capture_output=True, text=True).stdout
    lanes = {}
    for line in r.splitlines():
        if "run_worker.py" in line and "--family" in line:
            fam = line.split("--family")[1].split()[0]
            running = "T" not in line.split()[0]
            lanes[fam] = lanes.get(fam, 0) + (1 if running else 0)
    return lanes


def main():
    now = datetime.now()
    rows = []
    done_meta = []
    for arm, fam, vdir, cfg, k, wt in tasks():
        d = C.ckpt_dir(arm, vdir, cfg, k)
        m = None
        if (d / "meta.json").exists():
            try:
                m = json.loads((d / "meta.json").read_text())
            except Exception:                                    # noqa: BLE001
                m = None
        ok = bool(m and m.get("complete"))
        rows.append({"arm": arm, "family": fam, "config": cfg, "fold": k, "weight": wt, "done": ok})
        if ok:
            done_meta.append({"family": fam, "arm": arm, "seconds": float(m["seconds"]),
                              "finished": m.get("finished"), "threads": m.get("torch_threads"), "weight": wt})
    fams = sorted({r["family"] for r in rows})
    lanes = live_lanes()
    out = {"generated": now.isoformat(timespec="seconds"), "families": {}, "live_running_workers": lanes}
    for fam in fams:
        rr = [r for r in rows if r["family"] == fam]
        dm = sorted([m for m in done_meta if m["family"] == fam and m["finished"]], key=lambda m: m["finished"])
        recent = [m["seconds"] / m["weight"] for m in dm[-15:]]
        med = float(np.median(recent)) if recent else PRIOR.get(fam, float("nan"))
        last_hour = sum(1 for m in dm if datetime.fromisoformat(m["finished"]) > now - timedelta(hours=1))
        by_thr = {}
        for m in dm:
            if m["threads"] is not None:
                by_thr.setdefault(str(m["threads"]), []).append(m["seconds"])
        rem_units = sum(r["weight"] for r in rr if not r["done"])
        n_lanes = max(1, lanes.get(fam, 0))
        out["families"][fam] = {
            "tasks": len(rr), "done": sum(r["done"] for r in rr), "remaining": sum(not r["done"] for r in rr),
            "remaining_by_arm": {a: sum(1 for r in rr if r["arm"] == a and not r["done"]) for a in sorted({r["arm"] for r in rr})},
            "median_recent_fold_seconds": med, "median_seconds_by_torch_threads": {k: float(np.median(v)) for k, v in by_thr.items()},
            "folds_completed_last_hour": last_hour, "live_lanes": lanes.get(fam, 0),
            "remaining_hours_with_live_lanes": rem_units * med / 3600 / n_lanes}
    PERF.mkdir(parents=True, exist_ok=True)
    (PERF / f"throughput_{now:%Y%m%d_%H%M}.json").write_text(json.dumps(out, indent=1))
    p = PERF / "eta_history.csv"
    new = not p.exists()
    with open(p, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "family", "done", "remaining", "median_fold_s", "live_lanes", "remaining_h"])
        for fam, v in out["families"].items():
            w.writerow([now.isoformat(timespec="seconds"), fam, v["done"], v["remaining"],
                        round(v["median_recent_fold_seconds"], 1), v["live_lanes"], round(v["remaining_hours_with_live_lanes"], 2)])
    for fam, v in out["families"].items():
        print(f"{fam:8s} done {v['done']:4d}/{v['tasks']:4d} remaining {v['remaining']:4d} {v['remaining_by_arm']} "
              f"median {v['median_recent_fold_seconds']:6.0f}s lanes {v['live_lanes']} last-hour {v['folds_completed_last_hour']:3d} "
              f"-> {v['remaining_hours_with_live_lanes']:5.1f} h  threads {v['median_seconds_by_torch_threads']}")


if __name__ == "__main__":
    main()
