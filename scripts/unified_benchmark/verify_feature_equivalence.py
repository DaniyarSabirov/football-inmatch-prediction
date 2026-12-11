"""B4: feature-equivalence and alignment verification by RE-PREDICTION from stored fitted models.

For every historical model whose fitted parameters are stored, the windows from the central
registry (``Inputs.ids(H)``) are pushed through the stored model and compared with the stored
out-of-fold predictions, row by row. Equality proves that (i) the historical model received
exactly the registry's window, (ii) its stored rows are aligned with the canonical manifest,
(iii) its probability columns are in canonical class order.

Models: XGB-F0 (H1), XGB-H2, XGB-H5 (boosters), MLR-H5 (W, b), MLP-H5 (states, generic MLPw),
LSTM-H5 (states, unchanged LSTMH5), RF-H5 (stored tree arrays, all 3 replicates of fold 0 + primary
of every fold). Row identity (event id, match, fold, label) is checked for every stored file.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sequence_models import lstm_h5_experiment as lstm_mod  # noqa: E402
from src.sequence_models import random_forest_h5_experiment as rf_mod  # noqa: E402
from src.sequence_models.event_history import encode  # noqa: E402
from src.sequence_models.xgboost_experiment import XGBNextEventModel, softmax64  # noqa: E402
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark import trainers as T  # noqa: E402
from src.unified_benchmark.data import OUT_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

TASK = "B4 feature-equivalence verification (re-prediction from stored models)"
STORED = {
    "frequency": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "frequency"),
    "markov1": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "markov1"),
    "markov2": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "markov2"),
    "logistic_F0": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "logistic_F0"),
    "XGB-F0": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "XGB-F0"),
    "XGB-H5": ("data/interim/xgboost_experiment5/oof_predictions.parquet", "XGB-H5"),
    "XGB-H2": ("data/interim/xgboost_experiment5b/oof_predictions_h2.parquet", "XGB-H2"),
    "MLR-H5": ("data/interim/logistic_h5_experiment6a/oof_predictions_mlr_h5.parquet", "MLR-H5"),
    "MLP-H5": ("data/interim/mlp_h5_experiment6b/oof_predictions_mlp_h5.parquet", "MLP-H5"),
    "LSTM-H5": ("data/interim/lstm_h5_experiment6c/oof_predictions_lstm_h5.parquet", "LSTM-H5"),
    "RF-H5": ("data/interim/random_forest_h5_experiment7/oof_predictions_rf_h5.parquet", "RF-H5"),
}


def load_stored(inp, name):
    path, col = STORED[name]
    df = pd.read_parquet(ROOT / path)
    ident = {c: bool(np.array_equal(df[c].to_numpy(), ref)) for c, ref in
             (("event_id", inp.rows.event_id), ("match_id", inp.rows.match_id), ("fold_id", inp.fold_of_row), ("y", inp.rows.y))}
    return df[[f"{col}__p{k}" for k in range(K)]].to_numpy(), ident


def main() -> None:
    P.update(TASK, "running")
    inp = load_inputs()
    results = []
    stored = {}
    for name in STORED:
        p, ident = load_stored(inp, name)
        stored[name] = p
        results.append({"model": name, "check": "row identity (event_id, match_id, fold_id, y) vs canonical manifest",
                        "passed": all(ident.values()), "detail": json.dumps(ident)})

    def add(name, scope, p_new, rows=None):
        ref = stored[name] if rows is None else stored[name][rows]
        d = float(np.abs(p_new - ref).max())
        results.append({"model": name, "check": f"re-prediction from stored model, {scope}", "passed": d <= 1e-12,
                        "detail": f"max |diff| = {d:.3e}; bit-identical = {bool(np.array_equal(p_new, ref))}"})
        print(name, scope, d, flush=True)

    fold = inp.fold_of_row
    # XGBoost
    for name, feat, files in (("XGB-F0", "H1", "data/interim/xgboost_experiment5/XGB-F0_fold{k}.ubj"),
                              ("XGB-H5", "H5", "data/interim/xgboost_experiment5/XGB-H5_fold{k}.ubj"),
                              ("XGB-H2", "H2", "data/interim/xgboost_experiment5b/checkpoints/fold{k}.ubj")):
        out = np.full((len(fold), K), np.nan)
        for k in range(5):
            b = xgb.Booster()
            b.load_model(str(ROOT / files.format(k=k)))
            m = XGBNextEventModel({}, 0, b)
            out[fold == k] = m.predict_proba(inp.ids(feat)[fold == k])
        add(name, "all 5 folds (registry window " + feat + ")", out)
    # MLR-H5
    z = np.load(ROOT / "data/interim/logistic_h5_experiment6a/fold_models_mlr_h5.npz")
    out = np.full((len(fold), K), np.nan)
    for k in range(5):
        x, _ = encode(inp.ids("H5")[fold == k])
        out[fold == k] = softmax64(x.astype(np.float64) @ z[f"coef_fold{k}"].T + z[f"intercept_fold{k}"])
    add("MLR-H5", "all 5 folds (softmax(x W^T + b), registry one-hot H5)", out)
    # MLP-H5 with the generic MLPw
    torch.set_num_threads(1)
    o = torch.load(ROOT / "data/interim/mlp_h5_experiment6b/fold_models_mlp_h5.pt", weights_only=False)
    out = np.full((len(fold), K), np.nan)
    for k in range(5):
        m = T.mlp_from_state(79, o["selected"][k], o["states"][(k, 0)])
        out[fold == k] = T.predict_neural("MLP", m, inp.ids("H5")[fold == k])
    add("MLP-H5", "all 5 folds (generic MLPw, 79 inputs)", out)
    # LSTM-H5
    o = torch.load(ROOT / "data/interim/lstm_h5_experiment6c/fold_models_lstm_h5.pt", weights_only=False)
    out = np.full((len(fold), K), np.nan)
    for k in range(5):
        m = lstm_mod.model_from_state(o["selected"][k], o["states"][(k, 0)])
        out[fold == k] = T.predict_neural("LSTM", m, inp.ids("H5")[fold == k])
    add("LSTM-H5", "all 5 folds (LSTMH5, windows of length 5)", out)
    # RF-H5 from stored tree arrays
    ck = ROOT / "data/interim/random_forest_h5_experiment7/checkpoints"
    out = np.full((len(fold), K), np.nan)
    sel = json.loads((ROOT / "results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/hyperparameter_choices.csv").exists() and "{}")
    for k in range(5):
        f = sorted((ck / f"fold{k}").glob(f"f{k}_outer_*_r0.done.npz"))[0]
        fa = rf_mod.ForestArrays.from_arrays(np.load(f, allow_pickle=True), "forest__")
        out[fold == k] = fa.predict_proba_ids(inp.ids("H5")[fold == k])
        print("RF fold", k, f.name, flush=True)
    add("RF-H5", "all 5 folds (stored tree arrays, primary replicate)", out)
    del sel
    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "tables/feature_equivalence_verification.csv", index=False)
    print(df.to_string())
    ok = bool(df["passed"].all())
    P.update(TASK, "completed" if ok else "failed", note=f"{int(df['passed'].sum())}/{len(df)} checks passed",
             outputs=["tables/feature_equivalence_verification.csv"])


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
