"""Interruption-and-resumption audit of experiment 7 (RF-H5).

Context. The assistant session that prepared experiment 7 was interrupted (usage limit) on
2026-11-26 after the first pre-freeze benchmark had run and BEFORE the full experiment was
launched. This script verifies from logs, run metadata, file timestamps and checkpoint contents
that the interruption did not affect the experiment:

  1. no experiment process, checkpoint or result existed before the launch of the full run;
  2. the full run executed once (one experiment attempt), computed all 175 fits itself and loaded
     none from checkpoints; every checkpoint was written inside the run window, exactly once;
  3. the protocol frozen before the launch (configuration and source hashes) is the one executed;
  4. the repeated benchmark (attempt 1 crashed at its last step) produced identical model outputs
     and wrote nothing that the experiment read;
  5. an independent fresh refit of the fold-2 primary forest (the fold containing the exact-zero
     rows) reproduces its stored probabilities bit-identically, including the zero rows.

Output: ``<output_dir>/interruption_audit/`` (checks, summary, own checksum file).

Usage:
    .venv/bin/python scripts/audit_interruption_experiment7.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CFG = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
RES = ROOT / CFG["output_dir"]
ART = ROOT / CFG["artefact_dir"]
CK = ROOT / CFG["checkpoint_dir"]
OUT = RES / "interruption_audit"
CHECKS: list[dict] = []


def check(name, ok, value=None):
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL",
                   "value": value if isinstance(value, (str, type(None))) else json.dumps(value, default=str)})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {'' if value is None else value}", flush=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    st = json.loads((ART / "run_status.json").read_text())
    exp = [s for s in st["stages"] if s["stage"] == "experiment"]
    start, end = ts(exp[0]["started"]), ts(exp[-1]["ended"])
    check("full run: exactly one experiment attempt (no restart), exit code 0", len(exp) == 1 and exp[0]["exit_code"] == 0,
          {"run_id": st["run_id"], "started": exp[0]["started"], "ended": exp[-1]["ended"], "pid": exp[0]["pid"]})
    log = (ART / "run.log").read_text()
    m = re.findall(r"nested CV complete: (\d+) fits computed, (\d+) loaded from checkpoints", log)
    check("run log: 'nested CV complete: 175 fits computed, 0 loaded from checkpoints' (once)", m == [("175", "0")], m)
    check("run log: exactly one runner start (one data load) and no 'resumed' message",
          len(re.findall(r"INFO actions15_360current_v1: 690147 rows", log)) == 1 and "resumed" not in log)
    env = json.loads((RES / "environment.json").read_text())
    check("run metadata: computed_fits = 175, resumed_fits = 0", env["run_status"] == {"computed_fits": 175, "resumed_fits": 0},
          env["run_status"])
    fits = pd.read_csv(RES / "fit_log.csv")
    keys = fits.apply(lambda r: (r.fold_id, r.stage, r.held_inner_fold, r.candidate, r.seed), axis=1)
    check("fit log: 175 fits, no duplicated fit key, unique seeds", len(fits) == 175 and keys.is_unique and fits.seed.is_unique, len(fits))

    done = sorted(CK.rglob("*.done.npz"))
    others = sorted(p for p in CK.rglob("*") if p.is_file() and not p.name.endswith(".done.npz") and p.name != "fold_summary.json")
    mt = [dt.datetime.fromtimestamp(p.stat().st_mtime) for p in done]
    written = []
    for p in done:
        with np.load(p, allow_pickle=False) as z:
            written.append(ts(json.loads(str(z["__meta__"]))["checkpoint_written"]))
    check("175 completed-fit checkpoints, nothing else in the checkpoint directory except 5 fold summaries (no temp / partial files)",
          len(done) == 175 and not others and len(list(CK.rglob("fold_summary.json"))) == 5, {"done": len(done), "other": [o.name for o in others]})
    check("every checkpoint written (metadata timestamp and file mtime) inside the run window, i.e. AFTER the launch: none pre-existed",
          all(start <= w <= end for w in written) and all(start <= t <= end + dt.timedelta(seconds=2) for t in mt),
          {"first": min(written).isoformat(), "last": max(written).isoformat()})
    order = pd.Series([w for w in written]).sort_values()
    check("checkpoint write times strictly increasing in fit order (sequential single pass, no overwrite)",
          order.is_monotonic_increasing and order.is_unique)
    first_log = re.search(r"^(\S+ \S+),\d+ INFO", log, re.M).group(1)
    check("run log begins at the launch (no earlier entries); the session interruption predates it",
          ts(first_log.replace(" ", "T")) >= start - dt.timedelta(seconds=5), first_log)

    fr = json.loads((ART / "protocol_freeze.json").read_text())
    rec = env["source_files_sha256"]
    same = {"config": fr["sha256"]["configs/random_forest_h5_experiment7_v1.yaml"] == env["checkpoint_identifiers"]["config_sha256"],
            "model module": fr["sha256"]["src/sequence_models/random_forest_h5_experiment.py"] == rec["random_forest_h5_experiment.py"],
            "runner": fr["sha256"]["scripts/run_random_forest_h5_experiment7.py"] == rec["run_random_forest_h5_experiment7.py"],
            "supervisor (as executed)": fr["sha256"]["scripts/supervise_random_forest_h5_experiment7.py"] == rec["supervise_random_forest_h5_experiment7.py"]}
    check("protocol frozen before the launch (protocol_freeze.json) = protocol executed (hashes recorded by the run)", all(same.values()), same)
    check("freeze record precedes the launch", ts(fr["frozen_at"]) <= start, fr["frozen_at"])

    a1, a2 = (ART / "benchmark_attempt1_crashed_sparse_step.log").read_text(), (ART / "benchmark.log").read_text()
    pat = r"(benchmark [A-H] n_jobs=[48]): [0-9.]+ s, (.*)|(convergence [CEG] B=\d+: .*)"
    def outputs(text):     # model outputs only: drop wall-clock time and process RSS (machine state, not model output)
        return [re.sub(r", rss [0-9.]+ GB", "", g[0] + g[1] + g[2]) for g in re.findall(pat, text)]
    o1, o2 = outputs(a1), outputs(a2)
    check("benchmark attempt 1 (crashed at the final dense/sparse step) and attempt 2: identical model outputs (all fits, all "
          "convergence points; only wall-clock times differ)", o1 == o2[:len(o1)] and len(o1) == 34 and len(o2) == 34, len(o1))
    check("benchmark and smoke runs used only fold-0 INNER data and wrote no checkpoint (checkpoint dir created by the full run)",
          "outer_validation" not in a2 and min(written) >= start, None)

    # independent fresh refit of the fold-2 primary forest (contains the exact-zero rows)
    from sklearn.ensemble import RandomForestClassifier
    tb = pd.read_parquet(ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet")
    tb = tb[tb["tier"] == "tier_b"].reset_index(drop=True)
    from src.sequence_models.event_history import HistoryRows, encode
    rows = HistoryRows.from_table(tb)
    X = encode(rows.ctx)[0]
    folds = json.loads((ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/scenarioD15/folds.json").read_text())["scenarioD15"]
    f2 = next(f for f in folds if f["fold_id"] == 2)
    tr, va = np.isin(rows.match_id, f2["train_match_ids"]), np.isin(rows.match_id, f2["validation_match_ids"])
    path = next((CK / "fold2").glob("f2_outer_*_r0.done.npz"))
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        stored = z["proba"]
    c = meta["candidate"]
    m = RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"],
                               max_features=c["max_features"], random_state=meta["seed"], n_jobs=4, **CFG["random_forest"]["shared"])
    m.fit(X[tr], rows.y[tr])
    m.n_jobs = 1
    p = m.predict_proba(X[va])
    zero_new = np.flatnonzero(p[np.arange(va.sum()), rows.y[va]] == 0)
    zero_old = np.flatnonzero(stored[np.arange(va.sum()), rows.y[va]] == 0)
    check(f"fresh refit of the fold-2 primary forest ({c['name']}, seed {meta['seed']}): probabilities bit-identical to the stored "
          "ones, the same exact-zero rows", np.array_equal(p, stored) and np.array_equal(zero_new, zero_old),
          {"max_abs_diff": float(np.abs(p - stored).max()), "zero_rows": zero_new.tolist()})
    pred = pd.read_parquet(ART / "oof_predictions_rf_h5.parquet")
    check("prediction file: 690,147 rows, unique event ids, every row exactly once; fold-2 rows equal the refit",
          len(pred) == 690_147 and pred.event_id.is_unique
          and np.array_equal(pred.loc[va, [f"RF-H5__p{k}" for k in range(15)]].to_numpy(), p))

    t = pd.DataFrame(CHECKS)
    t.to_csv(OUT / "interruption_audit_checks.csv", index=False)
    n_fail = int((t.result == "FAIL").sum())
    (OUT / "interruption_audit_summary.json").write_text(json.dumps({"checks": len(t), "fail": n_fail,
                                                                     "verdict": "PASS" if n_fail == 0 else "FAIL"}, indent=1))
    (OUT / "checksums.json").write_text(json.dumps({"script_sha256": sha(Path(__file__)),
                                                    "files": {p.name: sha(p) for p in sorted(OUT.glob("interruption_audit_*"))}}, indent=1))
    print(f"{len(t)} checks, {n_fail} FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
