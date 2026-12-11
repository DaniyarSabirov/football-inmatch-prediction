r"""Real-data validation of the Newton polish of the MLR solver (experiment 8, amendment 21:00).

(a) --refit CONFIG FOLD: refits the primary MLR model of (CONFIG, FOLD) with polish="newton" and compares
    its out-of-fold probabilities with the stored (L-BFGS) checkpoint.
(b) --polish CONFIG FOLD: starts from the STORED coefficients of a checkpoint, polishes them with exact
    Newton to max|g| <= 2.5e-7 and measures how far the stored probabilities were from the optimum.
    The polished probabilities are saved to data/interim/.../solver_validation/ (the checkpoint itself is
    not modified).
Results are appended to tables/mlr_solver_validation.csv. Runs in an MLR-only process (no xgboost / torch).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/spatial_experiment8"))

from src.spatial_experiment8 import models as M  # noqa: E402
from src.spatial_experiment8.data import ART_DIR, OUT_DIR, load_canonical, load_feature_table  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402

import run_training as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["refit", "polish"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gtol32", type=float, default=1e-4)
    a = ap.parse_args()
    M.assert_runtime_isolation("MLR")
    cfg = yaml.safe_load(R.CONFIG.read_text())
    mc = cfg["mlr"]
    can = load_canonical()
    feats = load_feature_table(manifest=can.manifest)
    H, S, cols = R.design_inputs(can, feats, cfg["configurations"][a.config])
    f = next(g for g in can.inputs.folds if g.fold_id == a.fold)
    tr = np.isin(can.match, list(f.train_match_ids))
    va = np.isin(can.match, list(f.validation_match_ids))
    y = can.y
    d = R.ckpt_dir("primary", "MLR", a.config, a.fold, False)
    meta = json.loads((d / "meta.json").read_text())
    stored = np.load(d / "proba.npy")
    rid = np.load(d / "row_id.npy")
    if not np.array_equal(rid, can.manifest["row_id"].to_numpy()[va]):
        raise RuntimeError("row order differs from the checkpoint")
    pre = M.SpatialPreprocessor(cols).fit(S[tr]) if cols else None
    if pre is not None and not np.allclose(pre.mean, meta["preprocessor"]["mean"], rtol=0, atol=1e-12):
        raise RuntimeError("preprocessor differs from the checkpoint's")
    Xtr = M.mlr_design(H[tr], S[tr], pre)
    t0 = time.perf_counter()
    m = M.LBFGSMLR(float(mc["C"]), mc["max_iter_float32"], mc["max_iter_float64"], mc["gtol_float64"],
                   polish="newton", gtol32=a.gtol32)
    if a.mode == "refit":
        info = m.fit(Xtr, y[tr])
    else:
        z = np.load(d / "model.npz")
        theta = np.concatenate([z["coef"].T.ravel(), z["intercept"]])
        f0, g0 = M.mlr_objective_and_gradient64(theta, Xtr, y[tr], m.C)
        theta, f1, g1, it = M.newton_polish(theta, Xtr, y[tr], m.C, 2.5e-7, log=print)
        p = Xtr.shape[1]
        m.coef_, m.intercept_ = theta[: p * M.K].reshape(p, M.K).T.copy(), theta[p * M.K:].copy()
        info = {"objective_stored": f0, "max_abs_gradient_stored": float(np.abs(g0).max()), "objective": f1,
                "objective_decrease": f0 - f1, "max_abs_gradient": float(np.abs(g1).max()), "n_iter_float64": it,
                "converged": bool(np.abs(g1).max() <= mc["gtol_float64"])}
    secs = time.perf_counter() - t0
    new = m.predict_proba(M.mlr_design(H[va], S[va], pre))
    yv = y[va]
    row = {"mode": a.mode, "configuration": a.config, "fold": a.fold, "seconds": secs,
           "stored_max_abs_gradient": meta["refit"]["max_abs_gradient"], "stored_converged": meta["refit"]["converged"],
           "new_max_abs_gradient": info["max_abs_gradient"], "new_converged": info["converged"],
           "newton_iterations": info["n_iter_float64"], "float32_iterations": info.get("n_iter_float32"),
           "objective_decrease_vs_stored": info.get("objective_decrease"),
           "stored_val_strict_nll": float(E.nll_rows(yv, stored).mean()),
           "new_val_strict_nll": float(E.nll_rows(yv, new).mean()),
           "val_nll_difference_new_minus_stored": float(E.nll_rows(yv, new).mean() - E.nll_rows(yv, stored).mean()),
           "max_abs_probability_difference": float(np.abs(new - stored).max()),
           "argmax_agreement": float((new.argmax(1) == stored.argmax(1)).mean())}
    print(json.dumps(row, indent=1))
    out = OUT_DIR / "tables/mlr_solver_validation.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    vd = ART_DIR / "solver_validation" / a.mode / a.config.replace("+", "_") / f"fold{a.fold}"
    vd.mkdir(parents=True, exist_ok=True)
    np.save(vd / "proba.npy", new)
    buf = io.BytesIO()
    np.savez(buf, coef=m.coef_, intercept=m.intercept_)
    (vd / "model.npz").write_bytes(buf.getvalue())
    (vd / "info.json").write_text(json.dumps({**row, "info": info}, indent=1, default=float))


if __name__ == "__main__":
    main()
