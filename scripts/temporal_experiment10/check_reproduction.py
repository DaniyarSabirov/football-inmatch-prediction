"""Experiment 10 gate 3: compare the fold-0 baseline re-runs (experiment-10 worker, empty temporal block) with the
stored experiment-8/9 checkpoints, using the tolerances registered BEFORE the re-runs
(configs/temporal_features_experiment10_v1.yaml, reproduction_gates).

Writes results/temporal_features_experiment10_2026-12-15/tests/gate3_reproduction.{json,csv}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.spatial_experiment8.data import load_canonical  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402

CELLS = {"XGB": "H5+S-GEO", "MLR": "H5", "MLP": "H5+S-GEO", "LSTM": "H5+S-GEO"}
EXACT, LL_TOL, P_TOL = 1e-9, 1e-5, 1e-3


def selection(fam: str, m: dict):
    if fam == "XGB":
        return {"n_estimators": m.get("n_estimators"), "selected_candidate": m.get("selected_candidate")}
    if fam == "MLR":
        return {"C": m.get("selected_C"), "converged": (m.get("refit") or {}).get("converged")}
    return {"best_epoch": m.get("best_epoch"), "seed": m.get("seed")}


def main() -> None:
    canon = load_canonical()
    y = canon.manifest["target_class_id"].to_numpy()
    rows = []
    for fam, cfg in CELLS.items():
        new_d = D.ART_DIR / "checkpoints/reproduction" / fam / cfg.replace("+", "_") / "fold0"
        old_d = (C.EXP8_CKPT if fam in ("XGB", "MLR") else C.CKPT) / "primary" / fam / cfg.replace("+", "_") / "fold0"
        if not C.is_complete(new_d):
            rows.append({"family": fam, "configuration": cfg, "verdict": "NOT RUN"})
            continue
        pn, rn = np.load(new_d / "proba.npy"), np.load(new_d / "row_id.npy")
        po, ro = np.load(old_d / "proba.npy"), np.load(old_d / "row_id.npy")
        mn, mo = json.loads((new_d / "meta.json").read_text()), json.loads((old_d / "meta.json").read_text())
        same_rows = np.array_equal(rn, ro)
        yy = y[rn]
        lln = float(-np.log(pn[np.arange(len(yy)), yy]).mean())
        llo = float(-np.log(po[np.arange(len(yy)), yy]).mean())
        dmax = float(np.abs(pn - po).max()) if same_rows else np.inf
        sel_n, sel_o = selection(fam, mn), selection(fam, mo)
        if same_rows and dmax <= EXACT:
            verdict = "PASS-EXACT"
        elif same_rows and sel_n == sel_o and abs(lln - llo) <= LL_TOL and dmax <= P_TOL:
            verdict = "PASS-NUMERICAL"
        else:
            verdict = "FAIL"
        rows.append({"family": fam, "configuration": cfg, "fold": 0, "same_rows": same_rows, "n_rows": len(rn),
                     "strict_nll_new": lln, "strict_nll_stored": llo, "abs_nll_diff": abs(lln - llo),
                     "max_abs_prob_diff": dmax, "argmax_agreement": float((pn.argmax(1) == po.argmax(1)).mean()),
                     "selection_new": json.dumps(sel_n), "selection_stored": json.dumps(sel_o),
                     "seconds_new": mn.get("seconds"), "seconds_stored": mo.get("seconds"), "verdict": verdict})
    df = pd.DataFrame(rows)
    (D.OUT_DIR / "tests").mkdir(parents=True, exist_ok=True)
    df.to_csv(D.OUT_DIR / "tests" / "gate3_reproduction.csv", index=False)
    out = {"tolerances": {"pass_exact_max_abs_prob": EXACT, "numerical_abs_nll": LL_TOL, "numerical_max_abs_prob": P_TOL,
                          "numerical_requires_identical_selection": True},
           "results": df.to_dict("records"), "all_pass": bool(df["verdict"].str.startswith("PASS").all())}
    (D.OUT_DIR / "tests" / "gate3_reproduction.json").write_text(json.dumps(out, indent=1, default=str))
    print(df.to_string())


if __name__ == "__main__":
    main()
