r"""Interpretability of experiment 8 (development data; outer-validation rows only).

1. Grouped permutation importance (registered: XGB-H5+S-GEO+S-VIS, outer fold models, 3 repeats,
   seed 11): for every outer fold k, the fold-k model (trained without fold k) predicts fold k with the
   columns of ONE group permuted jointly across the fold's rows; importance = increase in strict log
   loss (pooled over the 5 folds). Groups: history (all one-hot columns), S-ACTOR, S-LOCAL,
   S-DIRECTIONAL, S-SHAPE, S-VIS. Also for XGB-H1+S-GEO (descriptive).
2. MLR coefficients of MLR-H1+S-GEO and MLR-H5+S-GEO: standardised spatial coefficients, centred
   across classes per feature (softmax identification), mean and SD over the 5 outer-fold models.
3. TreeSHAP (XGBoost pred_contribs, exact path-dependent TreeSHAP) of the fold-0 XGB-H5+S-GEO+S-VIS
   model on 20,000 seeded fold-0 validation rows (seed 13): mean |SHAP| per feature summed over
   classes, per group, and per (feature, class) for the spatial features.
Gain importance is not used.  Output: feature_importance_results.csv (+ tables/shap_*.csv).
Runs as an XGBoost-family process (no torch).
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
sys.path.insert(0, str(ROOT / "scripts/spatial_experiment8"))

from src.spatial_experiment8 import models as M  # noqa: E402
from src.spatial_experiment8 import progress  # noqa: E402
from src.spatial_experiment8.data import ART_DIR, OUT_DIR, load_canonical, load_feature_table  # noqa: E402
from src.spatial_experiment8.registry import FEATURES, columns_of  # noqa: E402
from src.sequence_models.event_history import encode  # noqa: E402
from src.unified_benchmark.evaluation import CLASSES  # noqa: E402

import run_training as R  # noqa: E402

GROUP_OF = {f["name"]: f["group"] for f in FEATURES}
TAB = OUT_DIR / "tables"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def nll(y, P):
    with np.errstate(divide="ignore"):
        return float(-np.log(P[np.arange(len(y)), y]).mean())


def permutation(can, feats, cfg, config, rows_out):
    import xgboost as xgb
    spec = cfg["configurations"][config]
    H, S, cols = R.design_inputs(can, feats, spec)
    X = M.xgb_design(H, S)
    n_hist = X.shape[1] - len(cols)
    groups = {"history": np.arange(n_hist)}
    for g in ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"):
        idx = [n_hist + i for i, c in enumerate(cols) if GROUP_OF[c] == g]
        if idx:
            groups[g] = np.array(idx)
    pi = cfg["evaluation"]["permutation_importance"]
    rng = np.random.default_rng(int(pi["seed"]))
    reps = int(pi["repeats"])
    y = can.y
    base_tot, perm_tot = 0.0, {(g, r): 0.0 for g in groups for r in range(reps)}
    for k in range(5):
        d = ART_DIR / "checkpoints/primary/XGB" / config.replace("+", "_") / f"fold{k}"
        b = xgb.Booster(model_file=str(d / "model.ubj"))
        b.set_param({"nthread": 4})
        va = np.where(can.fold == k)[0]
        Xv, yv = X[va], y[va]
        P0 = M.xgb_predict_proba(b, Xv)
        stored = np.load(d / "proba.npy")
        if np.abs(P0 - stored).max() > 1e-6:
            raise RuntimeError(f"{d}: reloaded model does not reproduce the stored predictions")
        base_tot += nll(yv, P0) * len(va)
        for g, idx in groups.items():
            for r in range(reps):
                Xp = Xv.copy()
                Xp[:, idx] = Xv[rng.permutation(len(va))][:, idx]
                perm_tot[(g, r)] += nll(yv, M.xgb_predict_proba(b, Xp)) * len(va)
        log(f"  permutation {config} fold {k} done")
    n = len(y)
    for g in groups:
        inc = [perm_tot[(g, r)] / n - base_tot / n for r in range(reps)]
        rows_out.append({"method": "grouped permutation importance (outer folds, pooled)", "family": "XGB",
                         "configuration": config, "feature_or_group": g, "class": "all",
                         "value": float(np.mean(inc)), "sd_over_repeats": float(np.std(inc, ddof=1)),
                         "unit": "increase in strict log loss (nats)", "n_rows": n})


def mlr_coefficients(config, rows_out):
    per_fold = []
    for k in range(5):
        d = ART_DIR / "checkpoints/primary/MLR" / config.replace("+", "_") / f"fold{k}"
        meta = json.loads((d / "meta.json").read_text())
        z = np.load(d / "model.npz")
        names = meta["design_columns"]
        coef = z["coef"]                                   # (K, p): history one-hot block + spatial block
        n_sp = len(names) - 1
        Wsp = coef[:, coef.shape[1] - n_sp:]
        per_fold.append(pd.DataFrame(Wsp - Wsp.mean(axis=0, keepdims=True), index=list(CLASSES), columns=names[1:]))
    stack = np.stack([f.to_numpy() for f in per_fold])
    mean, sd = stack.mean(0), stack.std(0, ddof=1)
    cols = per_fold[0].columns
    for j, c in enumerate(cols):
        for k, cl in enumerate(CLASSES):
            rows_out.append({"method": "MLR standardised coefficient, centred across classes (mean over 5 folds)",
                             "family": "MLR", "configuration": config, "feature_or_group": c, "class": cl,
                             "value": float(mean[k, j]), "sd_over_repeats": float(sd[k, j]),
                             "unit": "log-odds per training-SD (indicators / one-hot: per unit)", "n_rows": np.nan})
        rows_out.append({"method": "MLR coefficient magnitude: max over classes of |centred coefficient|",
                         "family": "MLR", "configuration": config, "feature_or_group": c, "class": "max",
                         "value": float(np.abs(mean[:, j]).max()), "sd_over_repeats": np.nan,
                         "unit": "log-odds per training-SD", "n_rows": np.nan})


def treeshap(can, feats, cfg, config, rows_out):
    import xgboost as xgb
    spec = cfg["configurations"][config]
    H, S, cols = R.design_inputs(can, feats, spec)
    X = M.xgb_design(H, S)
    _, hnames = encode(np.asarray(H, dtype=np.int64))
    names = list(hnames) + cols
    d = ART_DIR / "checkpoints/primary/XGB" / config.replace("+", "_") / "fold0"
    b = xgb.Booster(model_file=str(d / "model.ubj"))
    b.set_param({"nthread": 4})
    sh = cfg["evaluation"]["shap"]
    rng = np.random.default_rng(int(sh["seed"]))
    va = np.where(can.fold == 0)[0]
    pick = np.sort(rng.choice(va, int(sh["sample_rows"]), replace=False))
    contrib = b.predict(xgb.DMatrix(X[pick], nthread=4), pred_contribs=True)      # (n, K, d+1)
    contrib = np.asarray(contrib).reshape(len(pick), M.K, X.shape[1] + 1)
    margin = b.predict(xgb.DMatrix(X[pick], nthread=4), output_margin=True).reshape(len(pick), M.K)
    add_err = float(np.abs(contrib.sum(2) - margin).max())                          # local accuracy check
    mabs = np.abs(contrib[:, :, :-1]).mean(0)                                       # (K, d)
    tot = mabs.sum(0)
    for j, nm in enumerate(names):
        rows_out.append({"method": "TreeSHAP mean |contribution| summed over classes (fold-0 model, 20k fold-0 rows)",
                         "family": "XGB", "configuration": config, "feature_or_group": nm, "class": "sum",
                         "value": float(tot[j]), "sd_over_repeats": np.nan, "unit": "margin (log-odds scale)",
                         "n_rows": len(pick)})
    grp = {"history": [j for j, nm in enumerate(names) if nm not in GROUP_OF]}
    for g in ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"):
        grp[g] = [j for j, nm in enumerate(names) if GROUP_OF.get(nm) == g]
    for g, idx in grp.items():
        if idx:
            rows_out.append({"method": "TreeSHAP group sum of mean |contribution| (sum over classes)", "family": "XGB",
                             "configuration": config, "feature_or_group": g, "class": "sum",
                             "value": float(tot[idx].sum()), "sd_over_repeats": np.nan,
                             "unit": "margin (log-odds scale)", "n_rows": len(pick)})
    per_class = pd.DataFrame(mabs, index=list(CLASSES), columns=names)[[c for c in names if c in GROUP_OF]]
    per_class.to_csv(TAB / "shap_mean_abs_by_class_spatial.csv")
    return add_err


def main():
    t0 = time.perf_counter()
    M.assert_runtime_isolation("XGB")
    progress.update("interpretability", "running", "interpretability", "permutation / coefficients / TreeSHAP")
    cfg = yaml.safe_load(R.CONFIG.read_text())
    can = load_canonical()
    feats = load_feature_table(manifest=can.manifest)
    rows = []
    for c in ("H5+S-GEO+S-VIS", "H1+S-GEO"):
        if all((ART_DIR / "checkpoints/primary/XGB" / c.replace("+", "_") / f"fold{k}/meta.json").exists() for k in range(5)):
            permutation(can, feats, cfg, c, rows)
    for c in ("H1+S-GEO", "H5+S-GEO"):
        if all((ART_DIR / "checkpoints/primary/MLR" / c.replace("+", "_") / f"fold{k}/meta.json").exists() for k in range(5)):
            mlr_coefficients(c, rows)
    add_err = None
    if (ART_DIR / "checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold0/meta.json").exists():
        add_err = treeshap(can, feats, cfg, "H5+S-GEO+S-VIS", rows)
        log(f"TreeSHAP local accuracy: max |sum(contrib) - margin| = {add_err:.2e}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "feature_importance_results.csv", index=False)
    (TAB / "importance_status.json").write_text(json.dumps({"rows": len(df), "treeshap_additivity_max_error": add_err,
                                                            "seconds": time.perf_counter() - t0}, indent=1))
    progress.update("interpretability", "completed", "interpretability", f"{len(df)} rows",
                    outputs=["feature_importance_results.csv"])
    log("done")


if __name__ == "__main__":
    main()
