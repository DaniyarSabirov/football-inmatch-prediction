"""E1-E3: Empirical Frequency, Markov Chain (H1/H2/H5), Naive Bayes (H1/H2/H5), MLR (H1/H2/H5).

Nested match-grouped CV on the canonical folds; out-of-fold predictions written per configuration
to data/interim/unified_benchmark_audit/predictions/<CODE>_<H>.parquet (skipped if present).
Also the historical-rule Markov H2 (no <START> contexts) as a reproduction check of markov2.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark import fast_models as fm  # noqa: E402
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import ART_DIR, OUT_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.evaluation import check_probabilities  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

PRED = ART_DIR / "predictions"
JOBS = [("FREQ", "H1", True), ("MARKOV", "H1", True), ("MARKOV", "H2", True), ("MARKOV", "H5", True), ("MARKOVHIST", "H2", False),
        ("NB", "H1", True), ("NB", "H2", True), ("NB", "H5", True), ("MLR", "H1", True), ("MLR", "H2", True), ("MLR", "H5", True)]
TASKS = {"FREQ": "E1 count models: frequency, Markov H1/H2/H5", "MARKOV": "E1 count models: frequency, Markov H1/H2/H5",
         "MARKOVHIST": "E1 count models: frequency, Markov H1/H2/H5", "NB": "E2 Naive Bayes H1/H2/H5", "MLR": "E3 MLR H1/H2/H5 (unified)"}


def save_predictions(path: Path, inp, proba: np.ndarray) -> None:
    df = pd.DataFrame({"event_id": inp.rows.event_id, "match_id": inp.rows.match_id, "fold_id": inp.fold_of_row, "y": inp.rows.y})
    for k in range(K):
        df[f"p{k}"] = proba[:, k]
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/unified_benchmark_audit_v1.yaml").read_text())
    inp = load_inputs()
    PRED.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tables/selection").mkdir(parents=True, exist_ok=True)

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    for code, feat, start in JOBS:
        path = PRED / f"{code}_{feat}.parquet"
        task = TASKS[code]
        if path.exists():
            log(f"{code}-{feat}: exists, skipped")
            continue
        P.update(task, "running", note=f"{code}-{feat} running")
        t0 = time.perf_counter()
        model_code = "MARKOV" if code == "MARKOVHIST" else code
        ids = inp.ids(feat) if code != "FREQ" else inp.ids("H1")
        proba, recs = fm.nested_cv(model_code, ids, inp.rows.y, inp.rows.match_id, inp.folds, cfg, log, start_symbol=start)
        check_probabilities(proba)
        save_predictions(path, inp, proba)
        pd.DataFrame(recs).to_csv(OUT_DIR / f"tables/selection/{code}_{feat}.csv", index=False)
        log(f"{code}-{feat}: done in {time.perf_counter() - t0:.0f}s")
        P.update(task, "running", note=f"{code}-{feat} done ({time.perf_counter() - t0:.0f}s)")
    for task in set(TASKS.values()):
        P.update(task, "completed", note="all configurations written",
                 outputs=[f"data/interim/unified_benchmark_audit/predictions/{c}_{f}.parquet" for c, f, _ in JOBS if TASKS[c] == task])


if __name__ == "__main__":
    main()
