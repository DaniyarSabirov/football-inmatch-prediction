"""Experiment 11, Task 9.2: training vs validation loss and regularisation sensitivity from stored artefacts.

* XGB (experiment 8 primary): the stored booster of each outer fold is re-applied to its OUTER-TRAINING rows;
  training NLL vs the stored out-of-fold NLL gives the generalisation gap. The inner early-stopping curves give
  the inner-validation NLL beyond the selected round (overfitting in the number of rounds).
* MLR (experiment 8 primary, C = 10): training NLL from the stored coefficients, with the preprocessor refitted
  on the same outer-training rows (deterministic, as in run_training.fit_mlr).
* Regularisation sensitivity: inner pooled NLL of every candidate in the stored tuning-sensitivity arms
  (XGB theta_A / B / C; MLR C in {1, 10, 100}; MLP / LSTM candidates of experiment 9).
No model is refitted. Output: results/.../hypotheses/generalization_gap.csv, regularization_sensitivity.csv,
xgb_round_curves.csv
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/hypotheses"
E8 = ROOT / "data/interim/spatial_features_experiment8/checkpoints"


def main():
    import xgboost as xgb
    from src.spatial_experiment8 import models as M
    from src.spatial_experiment8.registry import columns_of
    from src.unified_spatial_experiment9.common import load_inputs
    OUT.mkdir(parents=True, exist_ok=True)
    canon, feats = load_inputs()
    y, mid, fold = canon.y, canon.match, canon.fold
    folds = canon.inputs.folds
    rows = []
    spec = {"H1": (1, []), "H5": (5, []), "H5+S-GEO": (5, ["S-GEO"]), "S-GEO": (0, ["S-GEO"]),
            "H5+S-GEO+S-VIS": (5, ["S-GEO", "S-VIS"])}
    for cfg, (w, groups) in spec.items():
        cols = columns_of(groups) if groups else []
        H = canon.history_ids(w)
        S = feats[cols].to_numpy(np.float64) if cols else np.zeros((len(y), 0))
        X = M.xgb_design(H, S if cols else None) if w else np.asarray(S, np.float32)
        for f in folds:
            d = E8 / "primary/XGB" / cfg.replace("+", "_") / f"fold{f.fold_id}"
            b = xgb.Booster(model_file=str(d / "model.ubj"))
            tr = np.isin(mid, list(f.train_match_ids))
            ptr = M.xgb_predict_proba(b, X[tr])
            pva = np.load(d / "proba.npy")
            rid = np.load(d / "row_id.npy")
            meta = json.loads((d / "meta.json").read_text())
            cur = np.asarray(meta["candidates"][meta["selected_candidate"]]["curve"])
            rows.append({"family": "XGB", "config": cfg, "fold": f.fold_id, "n_parameters_proxy": f"{meta['n_estimators']} rounds",
                         "train_nll": float(-np.log(ptr[np.arange(tr.sum()), y[tr]]).mean()),
                         "validation_nll": float(-np.log(pva[np.arange(len(rid)), y[rid]]).mean()),
                         "inner_best_nll": float(cur.min()), "inner_nll_at_stop": float(cur[-1]),
                         "rounds_selected": int(meta["n_estimators"]), "rounds_trained_inner": len(cur)})
        # MLR
        if True:
            from src.spatial_experiment8.models import SpatialPreprocessor, mlr_design, softmax64
            for f in folds:
                d = E8 / "primary/MLR" / cfg.replace("+", "_") / f"fold{f.fold_id}"
                if not d.exists():
                    continue
                z = np.load(d / "model.npz")
                tr = np.isin(mid, list(f.train_match_ids))
                pre = SpatialPreprocessor(cols).fit(S[tr]) if cols else None
                Xm = mlr_design(H[tr], S[tr], pre)
                P = softmax64(Xm @ z["coef"].T + z["intercept"])
                pva = np.load(d / "proba.npy")
                rid = np.load(d / "row_id.npy")
                rows.append({"family": "MLR", "config": cfg, "fold": f.fold_id,
                             "n_parameters_proxy": f"{z['coef'].size + z['intercept'].size} parameters",
                             "train_nll": float(-np.log(P[np.arange(tr.sum()), y[tr]]).mean()),
                             "validation_nll": float(-np.log(pva[np.arange(len(rid)), y[rid]]).mean())})
        print(cfg, "done", flush=True)
    g = pd.DataFrame(rows)
    g["gap_val_minus_train"] = g["validation_nll"] - g["train_nll"]
    g.to_csv(OUT / "generalization_gap.csv", index=False)
    print(g.groupby(["family", "config"])[["train_nll", "validation_nll", "gap_val_minus_train"]].mean().round(4))

    # regularisation sensitivity from the tuning-sensitivity arms (inner pooled NLL of every candidate)
    reg = []
    for p in sorted(glob.glob(str(E8 / "tuning_sensitivity/*/*/fold*/meta.json"))):
        m = json.loads(Path(p).read_text())
        parts = Path(p).parts
        if parts[-4] == "XGB":
            for c in m["candidates"]:
                reg.append({"family": "XGB", "config": parts[-3], "fold": m["fold"], "candidate": c["candidate"],
                            "setting": f"depth {c['max_depth']}, mcw {c['min_child_weight']}, lambda {c['reg_lambda']}, colsample {c['colsample_bytree']}",
                            "inner_nll": c["inner_log_loss"], "selected": c["candidate"] == m["selected_candidate"]})
        else:
            for Cv, v in m.get("inner_pooled_log_loss", {}).items():
                reg.append({"family": "MLR", "config": parts[-3], "fold": m["fold"], "candidate": Cv, "setting": f"C = {Cv}",
                            "inner_nll": v, "selected": float(Cv) == float(m["selected_C"])})
    for p in sorted(glob.glob(str(ROOT / "data/interim/unified_spatial_experiment9/checkpoints/tuning_sensitivity/*/*/fold*/meta.json"))):
        m = json.loads(Path(p).read_text())
        parts = Path(p).parts
        reg.append({"family": parts[-4], "config": parts[-3], "fold": int(parts[-2][4:]), "candidate": json.dumps(m.get("candidate")),
                    "setting": json.dumps(m.get("candidate")), "inner_nll": m.get("best_stop_log_loss"), "selected": None,
                    "note": "experiment 9 neural tuning arm: stopping-set NLL of this candidate"})
    pd.DataFrame(reg).to_csv(OUT / "regularization_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
